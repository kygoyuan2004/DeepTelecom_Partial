"""Free-space quadrotor echoes, adapted from Partial 9fee67c (Apache-2.0).

The original rotor offsets, weight law, h² convention and STFT window are
retained. The time law, changing pitch and synchronized station axis are new.
"""

from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import c
from scipy.signal import stft, windows

from deeptelecom.weather import specific_attenuation

from .config import UAV, Trajectory
from .links import combine, links, site_layout, station_clearance

if TYPE_CHECKING:
    from deeptelecom import SimulationConfig


def _bezier(points: np.ndarray, u: np.ndarray) -> np.ndarray:
    """de Casteljau with a shared normalized time parameter."""
    levels = points[None, :, :]
    while levels.shape[1] > 1:
        levels = levels[:, :-1] * (1 - u[:, None, None]) + levels[:, 1:] * u[:, None, None]
    return levels[:, 0]


def motion(uav: UAV, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample the body on [0,T). Also return an upper bound on continuous speed."""
    return sample_trajectory(uav.trajectory, uav.samples, fs)


def sample_trajectory(
    path: Trajectory, samples: int, fs: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Shared clock for mobility and point echoes. Smooth waypoint slopes vanish at knots."""
    if type(samples) is not int or not 1 <= samples <= 1_000_000:
        raise ValueError("samples must be an integer in [1, 1000000]")
    if type(fs) not in (int, float) or not 1e-9 <= fs <= 2e9:
        raise ValueError("Invalid trajectory sampling rate in Hz")
    path = Trajectory.model_validate(path.model_dump())
    t = np.arange(samples, dtype=np.float64) / fs
    duration = samples / fs
    points = np.array(path.points_m)
    if path.kind == "hover":
        return t, np.broadcast_to(points, (len(t), 3)), np.zeros((len(t), 3)), 0.0
    if path.kind == "waypoint":
        knots = np.array(path.times_s)
        if knots[-1] < duration:
            raise ValueError("Waypoint timestamps must cover the entire observation interval")
        dt = np.diff(knots)
        displacement = np.diff(points, axis=0)
        if np.any(np.linalg.norm(displacement, axis=-1) / path.max_speed_m_s > dt):
            raise ValueError("Waypoint speed exceeds max_speed_m_s")
        slopes = displacement / dt[:, None]
        idx = np.searchsorted(knots, t, side="right") - 1
        elapsed = (t - knots[idx])[:, None]
        if path.interpolation == "smooth":
            q = elapsed / dt[idx, None]
            body = points[idx] + (q**2 * (3 - 2 * q)) * displacement[idx]
            velocity = 6 * q * (1 - q) * slopes[idx]
            slopes = 1.5 * slopes
        else:
            velocity = slopes[idx]
            body = points[idx] + elapsed * velocity
    else:
        # Linear is a degree-one Bézier. Its derivative is constant.
        slopes = np.diff(points, axis=0) * (len(points) - 1) / duration
        body = _bezier(points, t / duration)
        velocity = _bezier(slopes, t / duration)
        velocity = np.broadcast_to(velocity, body.shape)
    speed_bound = float(np.linalg.norm(slopes, axis=1).max())
    if not np.isfinite(speed_bound) or speed_bound > path.max_speed_m_s:
        raise ValueError("Trajectory derivative bound exceeds max_speed_m_s")
    return t, body, velocity, speed_bound


def _omega(u: UAV) -> np.ndarray:
    rpm = u.rotor_rpm + np.asarray(u.rotor_rpm_offsets)
    return 2 * np.pi * rpm / 60 * u.rotor_directions


def check(config: "SimulationConfig") -> None:
    u, radio = config.uav, config.radio
    if not u or config.receivers or not config.transmitters or config.scene.id != "outdoor":
        raise ValueError("Point echoes require outdoor UAVs, stations and no separate receivers")
    if any(any(bs.velocity_m_s) for bs in config.transmitters):
        raise ValueError("Point echoes require stationary monostatic sites")
    if (
        not config.propagation.los
        or config.propagation.specular
        or radio.subcarriers != 1
        or radio.offsets_hz is not None
    ):
        raise ValueError("Point echoes require LOS and one carrier")
    tx, rx = config.antenna, config.rx_array
    if tx.polarization not in ("H", "V") or tx.polarization != rx.polarization:
        raise ValueError("Point echoes require matched single-polarization H/H or V/V")
    targets = [u, *config.companions]
    names = [obj.name for obj in [*targets, *config.transmitters]]
    if len(names) != len(set(names)):
        raise ValueError("UAV and station names must be unique")
    fs = radio.sample_rate_hz
    if not fs or fs <= 0:
        raise ValueError("Specify a positive slow-time sample_rate_hz for UAV echoes")
    for target in targets:
        if (target.samples, target.window, target.overlap, target.nfft) != (
            u.samples,
            u.window,
            u.overlap,
            u.nfft,
        ):
            raise ValueError("All targets must share the observation interval and STFT settings")
    count = u.samples * sum(1 + 4 * target.blades * target.points_per_blade for target in targets)
    sites = len(config.transmitters)
    bins = u.nfft * (1 + (u.samples - u.window) // (u.window - u.overlap))
    r, t = rx.rows * rx.columns, tx.rows * tx.columns
    if (
        sites * (count + bins) > 2_000_000
        or sites * count * (r + t) > 6_000_000
        or sites * count * r * t > 24_000_000
        or sites * u.samples * len(targets) * r * t > 1_000_000
    ):
        raise ValueError("Point, port-pair or STFT budget exceeded")
    specific_attenuation(radio.frequency_hz, config.weather)
    wavelength = c / radio.frequency_hz
    margin_m = station_clearance(config)
    flights = []
    for target in targets:
        _, body, _, speed = motion(target, fs)
        radius = np.sqrt(2.0) * target.arm_m + target.blade_radius_m
        # A Lipschitz envelope protects the unobserved intervals between discrete samples.
        clearance = radius + speed / fs
        if min(p[2] for p in target.trajectory.points_m) <= radius:
            raise ValueError("No guaranteed ground clearance for blades")
        for station in config.transmitters:
            dist = np.linalg.norm(body - station.position_m, axis=1)
            if np.any(dist <= clearance + margin_m):
                raise ValueError(
                    "Station too close to UAV for port clearance or synthetic array far field"
                )
        for pos, margin in flights:
            if np.any(np.linalg.norm(body - pos, axis=1) <= clearance + margin):
                raise ValueError("Cannot guarantee separation between UAVs")
        flights.append((body, clearance))
        omega = np.max(abs(_omega(target)))
        rotations = np.deg2rad(
            [target.roll_rate_deg_s, target.pitch_rate_deg_s, target.yaw_rate_deg_s]
        )
        max_speed = speed + omega * target.blade_radius_m + np.sum(abs(rotations)) * radius
        if max(2 * max_speed / wavelength, omega / (2 * np.pi)) >= fs / 2:
            raise ValueError(
                "Slow-time sampling violates the monostatic Doppler or rotor Nyquist bound"
            )


def _rotate(offset, velocity, angle, rate, axis):
    """Active rotation and its exact time derivative about a fixed positive axis."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    for a in (offset, velocity):
        x, y = a[..., i], a[..., j]
        a[..., i], a[..., j] = cos * x - sin * y, sin * x + cos * y
    velocity[..., i] -= rate * offset[..., j]
    velocity[..., j] += rate * offset[..., i]


def scatterers(u: UAV, fs: float, phase: float) -> dict[str, np.ndarray]:
    """Shared geometry contract, including fields available in historical bundles."""
    full = _kinematics(u, fs, phase)
    return {key: value for key, value in full.items() if key not in _ATTITUDE}


_ATTITUDE = {"roll_rad", "yaw_rad", "rotor_phase_rad", "rotor_omega_rad_s"}


def _kinematics(u: UAV, fs: float, phase: float, *, blade_phase_rad=None) -> dict[str, np.ndarray]:
    """Rigid body Rz(yaw) Ry(pitch) Rx(roll) with separately driven blade points."""
    t, body, velocity, _ = motion(u, fs)
    pitch = np.deg2rad(u.pitch_deg + u.pitch_rate_deg_s * t)
    omega = _omega(u)
    arm = u.arm_m * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    rotors, blades, samples = np.indices((4, u.blades, u.points_per_blade)).reshape(3, -1)
    radii = (samples + 1) * u.blade_radius_m / u.points_per_blade
    phi = (
        omega[rotors] * t[:, None]
        + phase
        + np.deg2rad(u.rotor_phase_offsets_deg)[rotors]
        + blades * 2 * np.pi / u.blades
    )
    if blade_phase_rad is not None:
        phi += np.asarray(blade_phase_rad)[rotors, blades]
    dx, dy = radii * np.cos(phi), radii * np.sin(phi)
    x, y = arm[rotors, 0] + dx, arm[rotors, 1] + dy
    offset = np.stack((x, y, np.zeros_like(x)), axis=-1)
    tip_velocity = np.stack((-dy, dx, np.zeros_like(dx)), axis=-1)
    if u.roll_deg or u.roll_rate_deg_s:
        tip_velocity *= omega[rotors, None]
        _rotate(
            offset,
            tip_velocity,
            np.deg2rad(u.roll_deg + u.roll_rate_deg_s * t),
            np.deg2rad(u.roll_rate_deg_s),
            0,
        )
        _rotate(offset, tip_velocity, pitch, np.deg2rad(u.pitch_rate_deg_s), 1)
    else:
        # Keep the evaluation order of the original pitch-only trajectories.
        _rotate(offset, tip_velocity, pitch, 0.0, 1)
        tip_velocity *= omega[rotors, None]
        tip_velocity += np.cross([0, np.deg2rad(u.pitch_rate_deg_s), 0], offset)
    if u.yaw_deg or u.yaw_rate_deg_s:
        _rotate(
            offset,
            tip_velocity,
            np.deg2rad(u.yaw_deg + u.yaw_rate_deg_s * t),
            np.deg2rad(u.yaw_rate_deg_s),
            2,
        )
    pos = np.concatenate((body[:, None], body[:, None] + offset), axis=1)
    vel = np.concatenate((velocity[:, None], velocity[:, None] + tip_velocity), axis=1)
    weights = np.r_[u.body_weight, np.full(len(rotors), u.blade_weight / u.points_per_blade)]
    return {
        "time_s": t,
        "trajectory_m": body,
        "velocity_m_s": velocity,
        "pitch_rad": pitch,
        "roll_rad": np.deg2rad(u.roll_deg + u.roll_rate_deg_s * t),
        "yaw_rad": np.deg2rad(u.yaw_deg + u.yaw_rate_deg_s * t),
        "rotor_omega_rad_s": omega,
        "rotor_phase_rad": phi.reshape(len(t), 4, -1)[:, :, 0].copy(),
        "scatterer_m": pos,
        "scatterer_velocity_m_s": vel,
        "rotor_id": np.r_[-1, rotors],
        "blade_id": np.r_[-1, blades],
        "scatterer_weight": weights,
    }


def spectrum(echo: np.ndarray, u: UAV, fs: float) -> dict[str, np.ndarray]:
    frequencies, t, z = stft(
        echo,
        fs=fs,
        window=windows.hann(u.window, sym=False),
        nperseg=u.window,
        noverlap=u.overlap,
        nfft=u.nfft,
        return_onesided=False,
        boundary=None,
        padded=False,
    )
    z = np.fft.fftshift(z, axes=-2)
    db = 20 * np.log10(np.maximum(abs(z), np.finfo(float).tiny))
    db -= db.max(axis=(-2, -1), keepdims=True)
    return {
        "stft": z,
        "stft_db": db,
        "stft_frequency_hz": np.fft.fftshift(frequencies),
        "stft_time_s": t,
        "stft_available_s": t + (u.window / 2 - 1) / fs,
    }


def _fleet_entry(target):
    """Stack fixed-size outputs even for aircraft with different blade counts."""
    return {
        "fleet_trajectory_m": target["trajectory_m"],
        "fleet_velocity_m_s": target["velocity_m_s"],
        "fleet_attitude_rad": np.stack(
            [target[k + "_rad"] for k in ("yaw", "pitch", "roll")], axis=-1
        ),
        "fleet_rotor_phase_rad": target["rotor_phase_rad"],
        "fleet_rotor_omega_rad_s": target["rotor_omega_rad_s"],
        "fleet_incident_body_power_mw": target["incident_body_power_mw"],
        "fleet_echo_ports_raw": target["echo_ports_raw"],
        "fleet_echo_ports": target["echo_ports"],
        "fleet_echo_raw": combine(target["echo_ports_raw"]),
        "fleet_echo": combine(target["echo_ports"]),
    }


def _target(config, u, phase, layout):
    geometry = _kinematics(u, config.radio.sample_rate_hz, phase)
    return geometry | links(config, geometry, layout)


def _layout(config):
    return site_layout(config) | {
        "station_m": np.array([bs.position_m for bs in config.transmitters])
    }


def _phase(config):
    return np.random.default_rng(config.seed).uniform(0, 2 * np.pi)


def _validate(config):
    from deeptelecom.config import validate

    if config.solver.backend != "point":
        raise ValueError("UAV echoes require the point backend")
    validate(config)


def run(config: "SimulationConfig") -> tuple[dict[str, np.ndarray], dict]:
    _validate(config)
    u = config.uav
    fs = config.radio.sample_rate_hz
    phase = _phase(config)
    layout = _layout(config)
    data = layout | _target(config, u, phase, layout)
    if config.companions:
        entries = [_fleet_entry(data)]
        for companion in config.companions:
            entries.append(_fleet_entry(_target(config, companion, phase, layout)))
        for key in tuple(entries[0]):
            data[key] = np.stack([entry.pop(key) for entry in entries])
        for key in ("echo_ports", "echo_ports_raw"):
            data[key] = data["fleet_" + key].sum(axis=0)
    data["echo"] = combine(data["echo_ports"])
    data["echo_raw"] = combine(data["echo_ports_raw"])
    data["echo_sqrt_mw"] = data["echo"] * 10 ** (data["site_power_dbm"][:, None] / 20)
    data["echo_power_mw"] = abs(data["echo_sqrt_mw"]) ** 2
    data.update(spectrum(data["echo"], u, fs))
    metadata = {
        "target": u.name,
        "targets": [obj.name for obj in (u, *config.companions)],
        "stations": [bs.name for bs in config.transmitters],
        "model": "Free space, scalar co-polar simultaneous monostatic sites, coherent point returns",
        "limits": "Uncalibrated scatterer weights. No clutter, mutual scattering, noise or cross-site links.",
        "echo_definition": "sum_rx_tx(echo_ports)/sqrt(Ntx*Nrx), independent of site power",
        "port_definition": "Sum weight * h_rx * h_tx over all scatterers and targets, no conjugation",
        "power_definition": "echo_power_mw is abs(echo)**2 * site power in mW, no calibrated RCS",
        "one_way_definition": "Primary target at the TX phase centre, including the TX element field",
        "phase_reference": "exp(-2j*pi*distance/wavelength), applies once per leg",
        "weather_loss_convention": "One leg per port. Synthetic panels use centre weather and direction",
        "sample_rate_hz": fs,
        "duration_s": u.samples / fs,
        "rotor_phase0_rad": phase,
        "rotor_omega_rad_s": 2 * np.pi * u.rotor_rpm / 60,
        "rotor_reference": "Shared seed phase plus per-target rotor_phase_offsets_deg. Scalar angular speed is nominal.",
        "attitude_order": ["yaw", "pitch", "roll"],
        "waveform": "Slow time, carrier only. Radio bandwidth is nominal, no range compression",
        "stft_window_s": u.window / fs,
        "stft_hop_s": (u.window - u.overlap) / fs,
        "stft_bin_hz": fs / u.nfft,
        "stft_inverse_window_hz": fs / u.window,
        "stft_reference": "Periodic Hann, per-station peak for stft_db, complex stft retains scale",
        "axes": {
            "one_way": ["station", "time", "scatterer"],
            "echo_ports": ["station", "rx_port", "tx_port", "time"],
            "echo": ["station", "time"],
            "stft": ["station", "frequency", "frame"],
            "trajectory_m": ["time", "xyz"],
        },
    }
    if config.companions:
        metadata["axes"].update(
            fleet_echo_ports=["target", "station", "rx_port", "tx_port", "time"],
            fleet_echo=["target", "station", "time"],
            fleet_trajectory_m=["target", "time", "xyz"],
            fleet_attitude_rad=["target", "time", "angle"],
        )
    return data, metadata


def verify_echo(config: "SimulationConfig", data: dict[str, np.ndarray]) -> None:
    """Check the entire point-model signal chain including the companion targets."""
    from .verify import verify

    verify(config, data)


def verify_field(config: "SimulationConfig", data: dict[str, np.ndarray]) -> None:
    """Backward-compatible entry point for single-target callers."""
    verify_echo(config, data)
