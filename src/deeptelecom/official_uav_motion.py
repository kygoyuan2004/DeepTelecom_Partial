"""Independent clock and geometry checks for the website's sample-zero format."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BPoly

from .official_uav_io import RATE, REVISION, N, OfficialUAV, identity
from .uav.config import Trajectory

_CLASSES = {
    "level_v0": (0, 0, 0),
    "pitch30_v10": (1, 30, 10),
    "pitch45_v10": (2, 45, 10),
    "single_blade_v0": (3, 0, 0),
}


@dataclass(frozen=True)
class Flight:
    seed: int
    pitch_deg: int
    speed: int
    rpm: float
    radius_m: float
    initial_phase: float
    snr_db: float
    start_fraction: float | None
    max_error_m: float
    min_range_m: float
    positions_m: np.ndarray

    def trajectory(self):
        # The platform's time-parametric polynomial has a different clock
        # from the website's path at constant arc speed. Preserve the exported
        # values at every snapshot, including any float32 rounding.
        p = self.positions_m
        if np.all(p == p[0]):
            return Trajectory(kind="hover", points_m=[p[0].tolist()])
        steps = np.diff(p, axis=0)
        if np.any(np.all(steps == 0, axis=1)):
            raise ValueError(
                "a partially stopped or quantized flight cannot map to moving waypoints"
            )
        # One guard knot at N/fs covers the platform's half-open time interval.
        end = p[-1] + steps[-1]
        return Trajectory(
            kind="waypoint",
            points_m=np.vstack([p, end]).tolist(),
            times_s=(np.arange(N + 1) / RATE).tolist(),
        )


def _leg(pack):
    r = pack.run
    clipped = r.flight_path_piece
    if r.flight_path_m is None:
        if clipped is not None or r.flight_path_pieces is not None:
            raise ValueError("incomplete flight leg")
        return
    points = np.asarray(r.flight_path_m)
    if (
        r.trajectory != "etoile_bezier"
        or r.flight_path_pieces != len(points) - 1
        or clipped is None
        or not 0 < clipped < len(points)
        or not np.all(points[:, 2] == points[0, 2])
    ):
        raise ValueError("invalid selected flight leg")
    # The map stores the chosen Catmull-Rom piece as a single rounded cubic.
    i = clipped - 1
    if len(points) == 2:
        expected = np.linspace(*points, 4)
    else:
        first, last = points[i : i + 2]
        a = (last - points[max(i - 1, 0)]) / 6
        b = (points[min(i + 2, len(points) - 1)] - first) / 6
        expected = np.stack((first, first + a, last - b, last))
    if np.max(abs(expected - pack.scenario.controls)) > 0.000500001:
        raise ValueError("selected flight leg differs from scenario controls")


def _consistent(pack):
    if not isinstance(pack, OfficialUAV) or identity(pack) != pack.data_sha256:
        raise ValueError("modified or invalid UAV package")
    r, sc = pack.run, pack.scenario
    if r.revision != REVISION:
        raise ValueError("unsupported upstream revision for the sample-zero motion clock")
    tip = r.class_id == "single_blade_v0"
    if (
        r.scene.rsplit(".", 1)[1] != sc.scene_name
        or r.trajectory != sc.body_trajectory_model
        or r.carrier_frequency_hz != sc.carrier_frequency_hz
        or r.carrier_frequency_hz not in (3.5e9, 10e9, 28e9)
        or r.scatterers != (1 if tip else 1 + 8 * sc.points_per_blade)
        or (tip and sc.points_per_blade != 1)
        or sc.etoile_start_fraction_min > sc.etoile_start_fraction_max
        or sc.noise_snr_min_db > sc.noise_snr_max_db
        or sc.stft_overlap >= sc.stft_window_size
        or sc.stft_window_size > sc.stft_nfft
    ):
        raise ValueError("inconsistent run, trajectory, carrier, STFT or scattering count")
    labels = set()
    sites = []
    for item in pack.stations:
        station, case, mat = item.scenario, item.run, item.materials
        skip = {"scene_tx_name", "bs_position_x", "bs_position_y", "bs_position_z"}
        dynamic = {"station_id", "bs_position_m"}
        if (
            item.id in labels
            or (case.station_id is None) != (case.bs_position_m is None)
            or case.station_id not in (None, item.id)
            or case.bs_position_m not in (None, station.position)
            or case.model_dump(exclude=dynamic) != r.model_dump(exclude=dynamic)
            or station.model_dump(exclude=skip) != sc.model_dump(exclude=skip)
            or mat != pack.stations[0].materials
        ):
            raise ValueError("stations must share a flight, settings, materials and seed")
        if mat is None:
            if case.materials_changed is not None:
                raise ValueError("missing material data")
        elif mat.frequency_hz != r.carrier_frequency_hz or sorted(mat.materials) != sorted(
            case.materials_changed or []
        ):
            raise ValueError("material data does not match the run")
        if any(np.max(abs(np.asarray(p) - station.position)) < 5e-4 for p in sites):
            raise ValueError("duplicate station location")
        sites.append(station.position)
        labels.add(item.id)
    if pack.preview_station not in labels:
        raise ValueError("invalid preview station")
    _leg(pack)


def reconstruct(pack: OfficialUAV) -> Flight:
    """Rebuild the seeded body path independently of CSV positions."""
    return _reconstruct(pack)[0]


def _arc_table(sc):
    curve = BPoly(sc.controls[:, None, :], [0.0, 1.0])
    grid = np.linspace(0.0, 1.0, 4096)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve(grid), axis=0), axis=1))]
    if distance[-1] <= 0:
        raise ValueError("zero-length Bezier curve")
    return curve, grid, distance


def radar_kinematics(pack: OfficialUAV, start: int, frames: int) -> np.ndarray:
    """Return the reference body velocity in m/s at absolute slow-time indices.

    The source takes a clipped secant in cubic parameter space. Differencing
    the exported float32 positions at 20 kHz amplifies coordinate rounding.
    Preserve float64 here so the caller can round body and blade terms separately.
    """
    if not all(type(value) is int or isinstance(value, np.integer) for value in (start, frames)):
        raise ValueError("integer radar window required")
    start, frames = int(start), int(frames)
    if start < 0 or frames < 1 or start + frames > N:
        raise ValueError("radar window outside the exported flight")
    flight = reconstruct(pack)
    if not flight.speed or flight.start_fraction is None:
        velocity = np.zeros((frames, 3), dtype=np.float64)
        velocity[:, 0] = flight.speed
        return velocity
    curve, grid, distance = _arc_table(pack.scenario)
    times = np.arange(start, start + frames, dtype=np.float64) / RATE
    u = np.interp(flight.start_fraction * distance[-1] + flight.speed * times, distance, grid)
    tangent = curve(np.minimum(1.0, u + 1e-4)) - curve(np.maximum(0.0, u - 1e-4))
    scale = np.linalg.norm(tangent, axis=1, keepdims=True)
    return flight.speed * (tangent / np.maximum(scale, 1e-12))


def scatter_parameters(pack):
    """Continue the exported four-rotor RNG sequence after the common initial phase."""
    if pack.run.class_id == "single_blade_v0":
        raise ValueError("radar transfer requires a quadrotor")
    _, rng = _reconstruct(pack)
    sc = pack.scenario
    phases = rng.uniform(-0.08, 0.08, (sc.num_rotors, sc.num_blades_per_rotor))
    weights = np.ones(1 + phases.size * sc.points_per_blade)
    weights[1:] = 0.18 / sc.points_per_blade
    span = sc.scatterer_weight_jitter_fraction
    if span:
        weights *= rng.uniform(1 - span, 1 + span, len(weights))
    return phases, weights


def _reconstruct(pack: OfficialUAV):
    """Rebuild the seeded body path independently of CSV positions."""
    _consistent(pack)
    r, sc = pack.run, pack.scenario
    index, pitch, speed = _CLASSES[r.class_id]
    seed = sc.random_seed + 100_000 * index
    rng = np.random.default_rng(seed)
    rpm = 60 * sc.rotor_frequency_hz * (1 + rng.uniform(-1, 1) * sc.rotor_frequency_jitter_fraction)
    radius = sc.blade_radius_m * (1 + rng.uniform(-1, 1) * sc.blade_radius_jitter_fraction)
    snr = float(rng.uniform(sc.noise_snr_min_db, sc.noise_snr_max_db))
    if not 0 < radius < sc.rotor_arm_length_m:
        raise ValueError("invalid sampled blade radius")

    def jitter():
        d = sc.position_jitter_m
        return rng.uniform(-d, d, 3) if d else np.zeros(3)

    # The linear-start draw occurs for both modes in the published seed sequence.
    body = np.array([sc.body_position_x, sc.body_position_y, sc.body_position_z]) + jitter()
    travel = (speed / RATE) * np.arange(N)
    fraction = None
    if r.trajectory == "linear":
        modeled = body + travel[:, None] * np.array([1.0, 0.0, 0.0])
    else:
        curve, u, dist = _arc_table(sc)
        total = dist[-1]
        lo = total * sc.etoile_start_fraction_min
        hi = min(total * sc.etoile_start_fraction_max, total - travel[-1])
        offset = rng.uniform(lo, hi) if hi > lo else lo
        fraction = float(offset / total)
        modeled = curve(np.interp(offset + travel, dist, u)) + jitter()
    phase = float(rng.uniform(0.0, 2 * np.pi))
    xyz = np.asarray(pack.positions_m)
    error = float(np.max(abs(xyz - modeled)))
    if error > 1e-4 or xyz[:, 2].min() <= 0:
        raise ValueError("positions.csv differs from the seeded trajectory or has invalid altitude")
    closest = min(
        float(np.min(np.linalg.norm(xyz - st.scenario.position, axis=1))) for st in pack.stations
    )
    if closest <= 0:
        raise ValueError("station coincides with body trajectory")
    return Flight(seed, pitch, speed, rpm, radius, phase, snr, fraction, error, closest, xyz), rng


def summary(pack, flight):
    return dict(
        data_sha256=pack.data_sha256,
        scene=pack.scenario.scene_name,
        class_id=pack.run.class_id,
        trajectory=pack.run.trajectory,
        flight_path_piece=pack.run.flight_path_piece,
        frequency_hz=pack.run.carrier_frequency_hz,
        sample_rate_hz=RATE,
        snapshots=N,
        duration_s=N / RATE,
        last_snapshot_s=(N - 1) / RATE,
        clock_error_s=0.0,
        max_abs_coordinate_error_m=flight.max_error_m,
        tolerance_m=1e-4,
        start_fraction=flight.start_fraction,
        nominal_speed_m_s=flight.speed,
        minimum_sampled_range_m=flight.min_range_m,
        pitch_deg=flight.pitch_deg,
        blade_radius_m=flight.radius_m,
        rotor_rpm=flight.rpm,
        scatterers=pack.run.scatterers,
        stations=[dict(id=item.id, position_m=item.scenario.position) for item in pack.stations],
        preview_station=pack.preview_station,
        upstream_revision=pack.run.revision,
        source_sionna_rt=pack.run.sionna_rt,
        script_hashes_verified=False,
        changed_materials=pack.run.materials_changed or [],
        geometry="checked against exported body samples",
        physical_validation="unvalidated",
    )
