"""Bind simulation tensors to their declared geometry without importing a ray tracer."""

from __future__ import annotations

import numpy as np

from .channels import C, ChannelData
from .config import SimulationConfig


def _match(data: ChannelData, key: str, expected: np.ndarray, *, exact: bool = False) -> None:
    actual = data.get(key)
    if (
        not isinstance(actual, np.ndarray)
        or actual.shape != expected.shape
        or actual.dtype.kind not in "fiu"
        or not np.isfinite(actual).all()
    ):
        raise ValueError(f"missing or invalid geometry tensor {key}")
    if exact:
        ok = np.array_equal(actual, expected)
    else:
        ok = np.allclose(actual, expected, rtol=2e-12, atol=1e-10)
    if not ok:
        raise ValueError(f"{key} does not match configured geometry")


def _ray_direction(d: ChannelData, side: str, delta: np.ndarray) -> np.ndarray:
    """World direction from one endpoint toward its adjacent point on a valid ray."""
    length = np.linalg.norm(delta, axis=-1)
    if not np.isfinite(length).all() or np.any(length <= 0):
        raise ValueError("undefined endpoint direction at coincident vertices")
    unit = delta / length[:, None]
    x, y, z = unit.T
    horizontal = np.hypot(x, y)
    theta = d[f"theta_{side}"][d["valid"]].astype(float)
    phi = d[f"phi_{side}"][d["valid"]].astype(float)
    # RT records float32 zenith and signed azimuth. Compare azimuth across the
    # +/-pi branch cut and allow the solver's zero convention near a pole.
    eps = np.finfo(np.float32).eps
    # The image method stores the direction of an unfolded float32 ray and
    # separately rounds the hit position. Reconstructing a short final leg
    # amplifies that transverse error by total length / leg length. Allow
    # eight float32 eps over the unfolded length, capped at 256 eps radians.
    distance = np.sum(d["lengths_m"][d["valid"]], axis=-1)
    tol = eps * np.clip(8 * distance / length, 64, 256)
    if np.any((theta < 0) | (theta > np.pi + eps)) or np.any(
        abs(theta - np.arctan2(horizontal, z)) > tol
    ):
        raise ValueError(f"theta_{side} disagrees with ray geometry")
    wrapped = (phi - np.arctan2(y, x) + np.pi) % (2 * np.pi) - np.pi
    pinned = (horizontal <= 100 * eps) & (abs(phi) <= tol)
    if (
        np.any(abs(phi) > np.pi + eps)
        or np.any((abs(wrapped) * horizontal > tol) & ~pinned)
        or np.any((horizontal == 0) & ~pinned)
    ):
        raise ValueError(f"phi_{side} disagrees with ray geometry")
    # Use the independently checked angles for the Doppler projection so a
    # short segment cannot amplify position rounding a second time.
    return np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1
    )


def _ground_hits(city, objects, d, r, t, p, depth, tx, rx, first, last):
    """Check single reflections independently on the known planar ground meshes.

    The final few metres of a reflected path can start at a float32 intersection
    formed from kilometre-scale triangle coordinates. For the three two-face ground
    meshes the exact unfolded intersection is available even without Sionna.
    """
    from .city_limits import BOUNDS
    from .rt_materials import ground_id

    ground = ground_id(city, objects)
    if ground is None or not np.any(depth == 1):
        return
    take = (depth == 1) & (d["objects"][0, r, t, p] == ground)
    if not np.any(take):
        return
    a, b = tx[t[take]], rx[r[take]]
    if np.any(a[:, 2] * b[:, 2] <= 0):
        raise ValueError("invalid endpoint for ground reflection")
    q = a + (b - a) * (a[:, 2] / (a[:, 2] + b[:, 2]))[:, None]
    q[:, 2] = 0
    raw = first[take]
    lo, hi = np.asarray(BOUNDS[city])
    # Four eps of the triangle diagonal bounds world-coordinate interpolation.
    bound = 4 * np.finfo(np.float32).eps * np.linalg.norm(hi - lo)
    if (
        np.any(np.linalg.norm(raw - q, axis=1) > bound)
        or np.any(abs(raw[:, 2]) > 1e-5)
        or np.any(q[:, :2] < lo)
        or np.any(q[:, :2] > hi)
    ):
        raise ValueError("ground reflection disagrees with the pinned plane")
    # Continue to use the existing angular and Doppler limits. The stored
    # vertices and the segment-length audit are deliberately left untouched.
    # In RT 2.2.1 (image_method.py, spawn_ray_to), k_tx points at the stored
    # hit. k_rx points at a normal-offset image of the transmitter to avoid a
    # self-intersection. Reconstruct only the latter direction. No saved
    # vertex, segment length, coefficient or angular tolerance changes here.
    dz = np.sign(b[:, 2]) * (1 + np.max(abs(a), axis=1)) * 100 * 2**-24
    if np.any(abs(a[:, 2]) <= abs(dz)):
        raise ValueError("degenerate mirror source within RT ground offset")
    w = (a[:, 2] - dz) / (a[:, 2] + b[:, 2] - dz)
    ray_hit = a + (b - a) * w[:, None]
    ray_hit[:, 2] = 0
    last[take] = ray_hit


def _ray_motion(
    c: SimulationConfig, d: ChannelData, tx: np.ndarray, rx: np.ndarray, object_map=None
) -> None:
    """Check angular tensors and endpoint Doppler for paths in a stationary scene."""
    mask = d["valid"]
    for key in ("theta_t", "phi_t", "theta_r", "phi_r", "doppler"):
        a = d.get(key)
        if (
            not isinstance(a, np.ndarray)
            or a.shape != mask.shape
            or a.dtype.kind != "f"
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"missing or invalid RT tensor {key}")
    if not mask.any():
        return
    r, t, p = np.nonzero(mask)
    depth = np.count_nonzero(d["interactions"][:, mask], axis=0)
    reflected = depth > 0
    first = rx[r].copy()
    last = tx[t].copy()
    if reflected.any():
        rr, tt, pp = r[reflected], t[reflected], p[reflected]
        first[reflected] = d["vertices"][0, rr, tt, pp]
        last[reflected] = d["vertices"][depth[reflected] - 1, rr, tt, pp]
    if object_map:
        _ground_hits(c.scene.id, object_map, d, r, t, p, depth, tx, rx, first, last)
    # Arrival points back from RX to the last bounce. Both velocity projections
    # are positive when the corresponding endpoint approaches its adjacent point.
    departure = _ray_direction(d, "t", first - tx[t])
    arrival = _ray_direction(d, "r", last - rx[r])
    vt = np.asarray([n.velocity_m_s for n in c.transmitters], float)[t]
    vr = np.asarray([n.velocity_m_s for n in c.receivers], float)[r]
    inverse_wavelength = c.radio.frequency_hz / C
    expected = np.sum(departure * vt + arrival * vr, axis=-1) * inverse_wavelength
    # The two terms may cancel. Scale round-off by the two speeds before summation.
    scale = (np.linalg.norm(vt, axis=-1) + np.linalg.norm(vr, axis=-1)) * inverse_wavelength
    if np.any(abs(d["doppler"][mask] - expected) > 1e-5 + 64 * np.finfo(np.float32).eps * scale):
        raise ValueError("doppler disagrees with endpoint velocities and ray geometry")


def _ray_segments(
    c: SimulationConfig, d: ChannelData, tx: np.ndarray, rx: np.ndarray, object_map=None
) -> None:
    valid = d["valid"]
    if valid.dtype.kind != "b" or valid.ndim != 3 or valid.shape[:2] != (len(rx), len(tx)):
        raise ValueError("invalid path mask")
    kinds = d["interactions"]
    vertices = d["vertices"]
    # RT 2.2.1 uses a one-slot PathsBuffer even at depth zero on nonempty links.
    # Empty Paths retain the requested depth. The dummy slot must contain no interaction.
    depth = max(int(valid.size > 0), c.solver.max_depth)
    if (
        kinds.shape != (depth, *valid.shape)
        or vertices.shape != kinds.shape + (3,)
        or kinds.dtype.kind not in "iu"
        or vertices.dtype.kind != "f"
    ):
        raise ValueError("invalid interaction axes")
    if (
        d["lengths_m"].shape != valid.shape + (len(kinds) + 1,)
        or d["elevations_deg"].shape != d["lengths_m"].shape
    ):
        raise ValueError("invalid segment axes")
    # RT 2.2.1 casts endpoints to float32. The adapter then computes lengths in float64.
    tx = tx.astype(np.float32).astype(float)
    rx = rx.astype(np.float32).astype(float)
    start = tx[None, :, None, :]
    end = rx[:, None, None, :]
    active = valid
    for i in range(len(kinds) + 1):
        if i < len(kinds):
            hit = valid & (kinds[i] != 0)
            if (
                np.any(hit & ~active)
                or np.any(kinds[i][hit] != 1)
                or (hit.any() and not c.propagation.specular)
            ):
                raise ValueError("invalid interaction type or order")
            active = hit
            stop = np.where(hit[..., None], vertices[i], end)
        else:
            stop = end
        delta = np.where(valid[..., None], stop - start, 0.0)
        length = np.linalg.norm(delta, axis=-1)
        elevation = np.rad2deg(np.arctan2(delta[..., 2], np.hypot(delta[..., 0], delta[..., 1])))
        if not np.allclose(d["lengths_m"][..., i], length, rtol=2e-12, atol=1e-10):
            raise ValueError("lengths_m disagrees with vertices and endpoints")
        if not np.allclose(d["elevations_deg"][..., i], elevation, rtol=2e-12, atol=1e-10):
            raise ValueError("elevations_deg disagrees with vertices and endpoints")
        start = stop
    _ray_motion(c, d, tx, rx, object_map)


def validate_geometry(c: SimulationConfig, d: ChannelData, *, object_map=None) -> None:
    """Rebuild coordinates from the configuration, not from the independently editable preview."""
    tx = np.asarray([node.position_m for node in c.transmitters], dtype=float)
    rx = np.asarray([node.position_m for node in c.receivers], dtype=float).reshape(-1, 3)
    _match(d, "tx_m", tx, exact=True)
    _match(d, "rx_m", rx, exact=True)
    _match(d, "frequency_hz", np.asarray(c.radio.frequency_hz), exact=True)
    if c.solver.backend == "point":
        from .uav.point import scatterers

        _match(d, "station_m", tx, exact=True)
        phase = np.random.default_rng(c.seed).uniform(0, 2 * np.pi)
        for key, expected in scatterers(c.uav, c.radio.sample_rate_hz, phase).items():
            _match(d, key, expected, exact=key in {"rotor_id", "blade_id", "time_s"})
        delta = d["scatterer_m"][None] - tx[:, None, None, :]
        ranges = np.linalg.norm(delta, axis=-1)
        _match(d, "range_m", ranges)
        radial = (delta * d["scatterer_velocity_m_s"][None]).sum(-1) / ranges
        _match(d, "doppler_hz", -2 * radial / (C / c.radio.frequency_hz))
        return
    _match(d, "time_s", np.zeros(1), exact=True)
    if c.solver.backend == "ris":
        from .ris import verify_panel

        verify_panel(c, d)
    else:
        _ray_segments(c, d, tx, rx, object_map)
