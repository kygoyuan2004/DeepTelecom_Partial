"""Optional cooperative receiving and reciprocal aperture routes on the joint clock."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .antennas import field, ports
from .channels import C
from .config import Motion
from .joint_fields import _ORIGIN, _loss, _radar_leg, _weight
from .mobility import _motion
from .ris_visibility import visible
from .uav.links import combine
from .uav.point import motion, spectrum


def panel_track(c):
    p = c.motion.panel or Motion()
    clock = SimpleNamespace(frames=c.uav.samples, rate_hz=c.radar_rate_hz)
    x, _, rpy = _motion(p, clock, c.link.ris.position_m)
    return x, Rotation.from_euler("xyz", rpy).as_matrix()


def clearance(c, stations):
    """Use a bounding sphere for the entire panel, including between samples."""
    s = c.link.ris
    radius = np.hypot(s.rows * s.row_pitch_m, s.columns * s.spacing_m) / 2
    centre, rotation = panel_track(c)
    panel = c.motion.panel
    speed = 0.0
    if panel and panel.trajectory:
        from .uav import sample_trajectory

        speed = sample_trajectory(panel.trajectory, c.uav.samples, c.radar_rate_hz)[3]
    spin = np.sum(np.abs((panel or Motion()).rpy_rate_rad_s))
    from .city_limits import check_crop

    edge_speed = speed + spin * radius
    check_crop(c.link.scene.id, centre, radius + speed / c.radar_rate_hz)
    if edge_speed:
        from .joint_clearance import swept_panel

        swept_panel(c, centre, rotation, edge_speed)
    if c.radar_panel and c.motion.control in ("optimal", "band_power") and c.scatter:
        raise ValueError(
            "coupled radar scattering needs configured control, the scalar optimizer is linear"
        )
    min_freq = (
        min(c.motion.carriers_hz or [c.link.radio.frequency_hz]) - c.link.radio.bandwidth_hz / 2
    )
    margin = C / min_freq + speed / c.radar_rate_hz + radius
    for u in (c.uav, *c.companions):
        _, x, _, v = motion(u, c.radar_rate_hz)
        bound = margin + np.sqrt(2) * u.arm_m + u.blade_radius_m + v / c.radar_rate_hz
        if np.min(np.linalg.norm(x - centre, axis=-1)) <= bound:
            raise ValueError("trajectory too close to the panel")
    if not c.radar_panel:
        return
    from .joint_fields import _radius

    span = max(_radius(a, min_freq) for a in (c.link.antenna, c.link.rx_array))
    for tx in c.link.transmitters:
        track = stations[tx.name]
        if (
            np.min(np.linalg.norm(track.position - centre, axis=-1))
            <= margin + span + track.speed_bound / c.radar_rate_hz
        ):
            raise ValueError("radar aperture too close to station")
    # The moving reflector can contribute up to twice its edge speed per leg.
    return 2 * edge_speed


def _through(c, fc, freq, x, cells, normals, area, pattern=None):
    """One aperture factor, shape [time, port or scatterer, frequency, subcell]."""
    delta = x[:, :, None, :] - cells[:, None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    angle = np.maximum(0.0, np.einsum("tpcs,ts->tpc", delta, normals) / distance)
    scale = np.sqrt(area * angle / (4 * np.pi)) / distance
    if pattern:
        array, rotation = pattern
        local = np.einsum("tpcs,tsj->tpcj", -delta, rotation)
        scale *= field(array, _ORIGIN, local)
    scale *= visible(c.link.scene, x[:, :, None, :], cells[:, None, :, :])
    raw = scale[:, :, None, :] * np.exp(
        (-2j * np.pi / C) * freq[None, None, :, None] * distance[:, :, None, :]
    )
    if not c.link.weather.enabled:
        return raw, raw
    loss = _loss(c, fc, distance, delta)
    return raw, raw * 10 ** (-loss[:, :, None, :] / 20)


def point_aperture(c, frame, d, points, freq):
    """BR and RU each already contain one aperture factor; add the target-side factor."""
    p = frame.ris
    area = p.spacing_m * p.row_pitch_m * p.fill_factor
    sides = _through(
        c,
        frame.radio.frequency_hz,
        freq,
        points[None],
        d["element_m"][None],
        np.asarray(p.normal)[None],
        area,
    )
    return tuple(side[0] * d["element_response"] for side in sides)


def couple(direct, aperture, station):
    return tuple(
        h + np.einsum("vfn,pfn->vpf", leg, side)
        for h, side, leg in zip(direct, aperture, station, strict=True)
    )


def _pose(c, i, panel, sl, step, source):
    centre, rotate = panel
    t = step * (c.uav.samples // c.motion.frames)
    rotation = rotate[sl] @ rotate[t].T
    xyz = source["element_m"][i, step] - centre[t]
    normal = source["panel_normal"][i, step]
    return (
        xyz @ rotation.transpose(0, 2, 1) + centre[sl, None, :],
        rotation @ normal,
        source["carrier_response"][i, step],
    )


def _station(c, fc, array, pos, rotation, points, pose, side, area):
    direct = _radar_leg(c, fc, array, pos, rotation, points)
    if pose is None:
        return direct
    cells, normals, coefficient = pose
    xyz = pos[:, None, :] + ports(array, _ORIGIN, fc) @ rotation.transpose(0, 2, 1)
    panel = _through(c, fc, np.array([fc]), xyz, cells, normals, area, (array, rotation))
    # Reciprocal channels use a transpose (no complex conjugation).
    return tuple(
        h + np.einsum("tpc,tvc->tpv", half[:, :, 0, :] * coefficient, leg[:, :, 0, :])
        for h, half, leg in zip(direct, side, panel, strict=True)
    )


def cooperative(c, i, stations, targets, source, baseline):
    """Each pair is a matched channel, before any timing offset or waveform mixing."""
    fc = source["carrier_hz"][i]
    tx, rx = c.link.antenna, c.link.rx_array
    nt, nr = tx.rows * tx.columns, rx.rows * rx.columns
    p = c.link.ris
    area = p.spacing_m * p.row_pitch_m * p.fill_factor / c.aperture_factor**2
    n = p.rows * p.columns * c.aperture_factor**2
    panel = panel_track(c) if c.radar_panel and p.mode != "off" else None
    locations = [stations[b.name] for b in c.link.transmitters]
    rotations = [Rotation.from_euler("ZYX", track.ypr).as_matrix() for track in locations]
    b = len(locations)
    stride = c.uav.samples // c.motion.frames
    pairs = [(r, t) for r in range(b) for t in range(b) if c.multistatic or r == t]
    shape = (len(targets), len(pairs), nr, nt, c.uav.samples)
    raw = np.zeros(shape, complex)
    wet = np.zeros(shape, complex)
    for u, (target, g) in enumerate(targets):
        weights = _weight(c, target, fc, g)
        peak = (b * (nt + nr) * len(weights) + nr * nt * len(pairs)) + (
            n * (len(weights) + nt + nr) if panel else 0
        )
        block = max(1, min(stride, 131072 // peak))
        for step in range(c.motion.frames):
            for k in range(0, stride, block):
                sl = slice(step * stride + k, step * stride + min(k + block, stride))
                points = g["scatterer_m"][sl]
                pose = side = None
                if panel:
                    pose = _pose(c, i, panel, sl, step, source)
                    side = _through(c, fc, np.array([fc]), points, pose[0], pose[1], area)
                send, receive = [], []
                for place, orient in zip(locations, rotations, strict=True):
                    args = place.position[sl], orient[sl], points, pose, side, area
                    send.append(_station(c, fc, tx, *args))
                    receive.append(send[-1] if tx == rx else _station(c, fc, rx, *args))
                for j, (r, t) in enumerate(pairs):
                    for dest, h, gain in zip((raw, wet), receive[r], send[t], strict=True):
                        result = h.swapaxes(-1, -2) @ (gain * weights[None, :, None])
                        dest[u, j, :, :, sl] = np.moveaxis(result, 0, -1)

    mono = [j for j, (r, t) in enumerate(pairs) if r == t]
    if c.radar_panel:
        target_echo = combine(wet[:, mono])
        total = target_echo.sum(0)
        baseline.update(
            echo_without_ris=baseline["echo"],
            echo=total,
            echo_raw=combine(raw[:, mono]).sum(0),
            echo_by_target=target_echo,
            echo_ports=wet[:, mono].sum(0),
            **spectrum(total, c.uav, c.radar_rate_hz),
        )
    if c.multistatic:
        y = combine(wet).reshape(len(targets), b, b, c.uav.samples)
        port = wet.sum(0).reshape(b, b, nr, nt, c.uav.samples).transpose(0, 2, 1, 3, 4)
        delay = baseline["body_round_trip_s"] / 2
        shift = baseline["body_doppler_hz"] / 2
        baseline.update(
            multistatic_echo=y.sum(0),
            multistatic_by_target=y,
            multistatic_raw=combine(raw).sum(0).reshape(b, b, c.uav.samples),
            multistatic_ports=port,
            bistatic_body_tau_s=delay[:, :, None, :] + delay[:, None, :, :],
            bistatic_body_doppler_hz=shift[:, :, None, :] + shift[:, None, :, :],
        )
    return baseline
