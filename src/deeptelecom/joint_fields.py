"""Analytic scatterer propagation. Positions in metres, complex voltage propagation."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .antennas import field, ports
from .channels import C, offsets
from .config import CITIES, Motion
from .layout import bounds
from .mobility import _motion
from .ris_visibility import screens, visible
from .uav.links import combine
from .uav.point import _kinematics, _omega, motion, spectrum
from .weather import loss_db, specific_attenuation


@dataclass(frozen=True)
class Track:
    position: np.ndarray
    velocity: np.ndarray
    ypr: np.ndarray
    speed_bound: float


def station_tracks(c, plan):
    clock = SimpleNamespace(frames=c.uav.samples, rate_hz=c.radar_rate_hz)
    tracks = {}
    for station in c.link.transmitters + c.link.receivers:
        movement = plan.nodes.get(station.name, Motion())
        x, v, dr = _motion(movement, clock, station.position_m)
        if movement.trajectory:
            from .uav import sample_trajectory

            speed = sample_trajectory(movement.trajectory, clock.frames, clock.rate_hz)[3]
        else:
            speed = 0.0
        tracks[station.name] = Track(x, v, dr[:, ::-1] + station.orientation_rad, speed)
    return tracks


def _clear(scene, x, margin):
    from .city_limits import check_crop

    check_crop(scene.id, x, margin)
    if np.any(x[:, 2] <= margin):
        raise ValueError("joint trajectory violates ground clearance")
    if scene.id not in ("outdoor", *CITIES):
        low, high = bounds(scene)
        if np.any(x <= low + margin) or np.any(x >= high - margin):
            raise ValueError("joint trajectory outside room clearance")
    for low, high in screens(scene):
        if np.any(np.linalg.norm(x - np.clip(x, low, high), axis=1) <= margin):
            raise ValueError("joint trajectory intersects a surface or its safety margin")


def _radius(a, frequency):
    return (
        C
        / (2 * frequency)
        * np.hypot(
            (a.rows - 1) * a.vertical_spacing_lambda, (a.columns - 1) * a.horizontal_spacing_lambda
        )
    )


def check_geometry(c, stations):
    link = c.link
    carriers = c.motion.carriers_hz or [link.radio.frequency_hz]
    for fc in carriers:
        specific_attenuation(fc, link.weather)
    wavelength = C / min(carriers)
    fs = c.radar_rate_hz
    min_r = C / (min(carriers) + min(offsets(link.radio)))
    antennas = (link.antenna, link.rx_array)
    span = max(_radius(a, min(carriers)) for a in antennas)
    # Radar array phase-centre approximation only outside its far field.
    station_guard = max(
        [min_r + span]
        + [8 * _radius(a, min(carriers)) ** 2 / wavelength for a in antennas if a.synthetic_array]
    )
    max_station_speed = 0.0
    tx_names = {s.name for s in link.transmitters}
    for name, node in stations.items():
        radius = span if name in tx_names else _radius(link.rx_array, min(carriers))
        _clear(link.scene, node.position, radius + node.speed_bound / fs)
        if name in tx_names:
            spin = np.sum(abs(np.asarray(c.motion.nodes.get(name, Motion()).rpy_rate_rad_s)))
            max_station_speed = max(max_station_speed, node.speed_bound + radius * spin)
    from .joint_cooperative import clearance

    max_station_speed += clearance(c, stations) or 0.0
    aircraft = []
    for target in (c.uav, *c.companions):
        _, x, _, speed = motion(target, fs)
        extent = np.sqrt(2) * target.arm_m + target.blade_radius_m
        margin = extent + speed / fs
        _clear(link.scene, x, margin)
        for name, station in stations.items():
            if c.air_receivers.get(name) == target.name:
                continue
            d = np.linalg.norm(x - station.position, axis=-1)
            if np.min(d) <= station_guard + margin + station.speed_bound / fs:
                raise ValueError("UAV inside station clearance or synthetic array near field")
        for position, gap in aircraft:
            if np.min(np.linalg.norm(x - position, axis=1)) <= margin + gap:
                raise ValueError("cannot guarantee separation between UAVs")
        aircraft.append((x, margin))
        omega = np.max(abs(_omega(target)))
        spin = np.deg2rad(
            sum(
                abs(v)
                for v in (target.yaw_rate_deg_s, target.pitch_rate_deg_s, target.roll_rate_deg_s)
            )
        )
        v = speed + max_station_speed + extent * spin + omega * target.blade_radius_m
        if max(2 * v * max(carriers) / C, omega / (2 * np.pi)) >= fs / 2:
            raise ValueError("radar sampling violates the relative Doppler or rotor Nyquist bound")


def _weight(c, u, fc, geo):
    weights = geo["scatterer_weight"].copy()
    if u.name in c.point_rcs_m2:
        # |h_tx h_rx w|² = lambda² sigma / [(4pi)³ R_tx² R_rx²].
        weights[0] = np.sqrt(4 * np.pi * c.point_rcs_m2[u.name]) * fc / C
    return weights


def geometry(c):
    phase = np.random.default_rng(c.link.seed).uniform(0, 2 * np.pi)
    return [(u, _kinematics(u, c.radar_rate_hz, phase)) for u in (c.uav, *c.companions)]


def _loss(c, fc, d, delta):
    elevation = np.rad2deg(np.arctan2(delta[..., 2], np.hypot(delta[..., 0], delta[..., 1])))
    return loss_db(c.link.weather, fc, d, elevation)


_ORIGIN = SimpleNamespace(position_m=[0.0, 0.0, 0.0], orientation_rad=[0.0, 0.0, 0.0])


def _radar_leg(c, fc, array, position, rotation, points):
    xyz = position[:, None, :] + ports(array, _ORIGIN, fc) @ rotation.transpose(0, 2, 1)
    if array.synthetic_array:
        v = points - position[:, None, :]
        d = np.linalg.norm(v, axis=-1)
        # Plane-wave offset, same visibility convention as the exact port path at the centre.
        projection = np.einsum("npi,nki->npk", v / d[..., None], xyz - position[:, None, :])
        length = d[..., None] - projection
        gain = field(array, _ORIGIN, v @ rotation) * visible(
            c.link.scene, position[:, None, :], points
        )
        amp = (C / (4 * np.pi * fc) * gain / d)[..., None]
        att = _loss(c, fc, d, v)[..., None]
    else:
        v = points[:, :, None, :] - xyz[:, None, :, :]
        length = np.linalg.norm(v, axis=-1)
        gain = field(array, _ORIGIN, np.einsum("npki,nij->npkj", v, rotation))
        gain *= visible(c.link.scene, xyz[:, None, :, :], points[:, :, None, :])
        amp = C / (4 * np.pi * fc) * gain / length
        att = _loss(c, fc, length, v)
    raw = amp * np.exp(-2j * np.pi * fc / C * length)
    return raw, raw * 10 ** (-att / 20)


def radar(c, fc, stations, targets):
    u = c.uav
    b = len(c.link.transmitters)
    tx, rx = c.link.antenna, c.link.rx_array
    nt, nr = tx.rows * tx.columns, rx.rows * rx.columns
    shape = (len(targets), b, nr, nt, u.samples)
    raw = np.empty(shape, complex)
    signal = np.empty(shape, complex)
    ranges = np.empty((len(targets), b, u.samples))
    doppler = np.empty_like(ranges)
    clear = np.empty(ranges.shape, bool)
    for j, bs in enumerate(c.link.transmitters):
        station = stations[bs.name]
        rotations = Rotation.from_euler("ZYX", station.ypr).as_matrix()
        for k, (target, g) in enumerate(targets):
            weights = _weight(c, target, fc, g)
            delta = g["trajectory_m"] - station.position
            distance = np.linalg.norm(delta, axis=-1)
            velocity = g["velocity_m_s"] - station.velocity
            ranges[k, j] = distance
            doppler[k, j] = -2 * fc / C * np.sum(delta * velocity, axis=-1) / distance
            clear[k, j] = visible(c.link.scene, station.position, g["trajectory_m"])
            chunk = max(1, 131072 // (len(weights) * (nt + nr) + nr * nt))
            for first in range(0, u.samples, chunk):
                sl = slice(first, first + chunk)
                args = station.position[sl], rotations[sl], g["scatterer_m"][sl]
                t = _radar_leg(c, fc, tx, *args)
                r = t if tx == rx else _radar_leg(c, fc, rx, *args)
                for into, a, h in zip((raw, signal), r, t, strict=True):
                    pair = a.swapaxes(-1, -2) @ (h * weights[None, :, None])
                    into[k, j, :, :, sl] = np.moveaxis(pair, 0, -1)
    echoes = combine(signal)
    echo = echoes.sum(axis=0)
    return dict(
        echo=echo,
        echo_raw=combine(raw).sum(axis=0),
        echo_by_target=echoes,
        echo_ports=signal.sum(axis=0),
        body_round_trip_s=2 * ranges / C,
        body_doppler_hz=doppler,
        body_visible=clear,
        **spectrum(echo, u, c.radar_rate_hz),
    )


def _leg(c, frame, positions, g, array, node, freq):
    v = g[None, :, :] - positions[:, None, :]
    d = np.linalg.norm(v, axis=-1)
    fc = frame.radio.frequency_hz
    atten = _loss(c, fc, d, v)
    scale = field(array, node, v) * visible(frame.scene, positions[:, None, :], g)
    raw = (
        scale[..., None]
        * C
        / (4 * np.pi * d[..., None] * freq)
        * np.exp(-2j * np.pi / C * d[..., None] * freq)
    )
    return raw, raw * 10 ** (-atten[..., None] / 20)


def scattered(c, frame, d, targets, sample, clear=None):
    """Target-induced field from exactly the same blade positions as the echo."""
    shape = (len(targets), *d["mimo_cfr"].shape)
    wet = np.zeros(shape, complex)
    dry = np.zeros(shape, complex)
    if not c.scatter:
        return dry, wet
    fc = frame.radio.frequency_hz
    freq = fc + offsets(frame.radio)
    for k, (u, g) in enumerate(targets):
        xyz = g["scatterer_m"][sample]
        weights = _weight(c, u, fc, g)[:, None]
        if u.name in c.point_rcs_m2:
            weights = weights * (freq / fc)
        incoming = [
            _leg(c, frame, tx, xyz, frame.antenna, bs, freq)
            for bs, tx in zip(frame.transmitters, d["tx_port_m"], strict=True)
        ]
        coupled = c.radar_panel and frame.ris.mode != "off"
        if coupled:
            from .joint_cooperative import couple, point_aperture

            aperture = point_aperture(c, frame, d, xyz, freq)
            incoming = [
                couple(pair, aperture, (clear["all_h_br"][ti], d["all_h_br"][ti]))
                for ti, pair in enumerate(incoming)
            ]
        for r, ue in enumerate(frame.receivers):
            if c.air_receivers.get(ue.name) == u.name:
                continue
            out = _leg(c, frame, d["rx_port_m"][r], xyz, frame.rx_array, ue, freq)
            if coupled:
                out = couple(out, aperture, (clear["all_h_ru"][r], d["all_h_ru"][r]))
            for t, pair in enumerate(incoming):
                for dest, br, ru in zip((dry, wet), pair, out, strict=True):
                    dest[k, r, :, t] = np.einsum("vpf,upf->vuf", ru, br * weights)
    return dry, wet
