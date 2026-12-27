"""Bounded, axis-aligned planar surfaces for RT and clearance checks."""

from __future__ import annotations

import numpy as np


def bounds(scene):
    return np.asarray(scene.bounds_m or [[-2, -5, 0], [12, 5, 4]], dtype=float)


def _in_plane(a, b, lo, hi):
    first, last = 0.0, 1.0
    for axis in range(3):
        delta = b[axis] - a[axis]
        if delta == 0.0:
            if not lo[axis] <= a[axis] <= hi[axis]:
                return False
        else:
            s, t = sorted(((lo[axis] - a[axis]) / delta, (hi[axis] - a[axis]) / delta))
            first, last = max(first, s), min(last, t)
    return first <= last and last > 0 and first < 1


def intersections(scene, start, end):
    """Count finite surface crossings using the open segment between two points."""
    hit = {}
    a, b = np.asarray(start, float), np.asarray(end, float)
    for wall in scene.surfaces:
        lo, hi = np.asarray(wall.corners_m, float)
        axis = int(np.flatnonzero(lo == hi)[0])
        if a[axis] == b[axis]:
            crossing = a[axis] == lo[axis] and _in_plane(a, b, lo, hi)
        else:
            t = (lo[axis] - a[axis]) / (b[axis] - a[axis])
            q = a + t * (b - a)
            crossing = 0 < t < 1 and np.all(lo - 1e-10 <= q) and np.all(q <= hi + 1e-10)
        if crossing:
            hit[wall.name] = (
                wall.material.category
                if wall.material
                else (scene.material.category if scene.material else "slab")
            )
    return hit


def blocked(scene, start, end):
    if scene.id == "blocked":
        x = scene.screen_x_m if scene.screen_x_m is not None else 5
        if (start[0] - x) * (end[0] - x) < 0:
            return True
    return bool(intersections(scene, start, end))


def check_layout(c):
    from .config import ROOMS

    s = c.scene
    sid = s.id
    if c.solver.backend == "sionna":
        tx = np.array([t.position_m for t in c.transmitters], dtype=np.float32)
        rx = np.array([r.position_m for r in c.receivers], dtype=np.float32).reshape(-1, 3)
        if np.any(np.all(tx[:, None, :] == rx[None, :, :], axis=2)):
            raise ValueError("TX/RX positions coincide at RT float32 precision")
    if sid not in ROOMS and s.bounds_m is not None:
        raise ValueError("bounds_m requires room, blocked or reflector")
    if s.screen_x_m is not None and sid != "blocked":
        raise ValueError("screen_x_m requires blocked scene")
    if s.surfaces and (sid not in (*ROOMS, "outdoor") or c.solver.backend not in ("sionna", "ris")):
        raise ValueError("custom surfaces require procedural RT or a RIS aperture")
    if sid not in (*ROOMS, "outdoor"):
        return
    lo, hi = bounds(s)
    if np.any(hi - lo < 0.05) or np.any(hi - lo > 5000):
        raise ValueError("each scene span must be between 5 cm and 5 km")
    x = s.screen_x_m if s.screen_x_m is not None else 5
    indoor = sid in ROOMS
    if sid == "blocked" and not (lo[0] + 0.001 < x < hi[0] - 0.001):
        raise ValueError("screen outside room")
    nodes = np.array([p.position_m for p in c.transmitters + c.receivers])
    if indoor:
        if (
            np.any(nodes <= lo + 1e-5)
            or np.any(nodes >= hi - 1e-5)
            or (sid == "blocked" and np.min(np.abs(nodes[:, 0] - x)) < 1e-5)
        ):
            raise ValueError("node outside room or on screen")
        if c.weather.enabled:
            raise ValueError("indoor exposure undefined, use outdoor")
    seen = set()
    planes = []
    for w in s.surfaces:
        if w.name in seen:
            raise ValueError("duplicate surface name")
        seen.add(w.name)
        a, b = np.asarray(w.corners_m, float)
        if np.any(a > b) or np.count_nonzero(a == b) != 1 or np.any((b - a > 0) & (b - a < 0.01)):
            raise ValueError("corners_m must define an ordered axis-aligned rectangle")
        axis = int(np.flatnonzero(a == b)[0])
        if indoor and (
            np.any(a < lo)
            or np.any(b > hi)
            or a[axis] in (lo[axis], hi[axis])
            or (sid == "blocked" and axis == 0 and a[0] == x)
        ):
            raise ValueError("surface outside bounds or coplanar with room wall")
        if np.any(np.all((a - 1e-5 <= nodes) & (nodes <= b + 1e-5), axis=1)):
            raise ValueError("node on a surface")
        if c.solver.backend == "sionna" and c.propagation.los:
            # A zero-thickness mesh has no well-defined ray hit along its own plane.
            for tx in c.transmitters:
                if tx.position_m[axis] == a[axis] and any(
                    rx.position_m[axis] == a[axis] and _in_plane(tx.position_m, rx.position_m, a, b)
                    for rx in c.receivers
                ):
                    raise ValueError("coplanar LOS intersects a zero-thickness surface")
        if w.material and not w.material.min_hz <= c.radio.frequency_hz <= w.material.max_hz:
            raise ValueError("surface material frequency unsupported")
        for k, u, v in planes:
            if (
                k == axis
                and a[k] == u[k]
                and np.count_nonzero(np.minimum(b, v) > np.maximum(a, u)) == 2
            ):
                raise ValueError("overlapping coplanar surfaces")
        planes.append((axis, a, b))


def triangles(s):
    """Group quads by physical material. One mesh per group, no duplicated faces."""
    from .config import MaterialSpec
    from .scenes import geom

    lo, hi = bounds(s)
    ratio = (hi - lo) / np.array([14, 10, 4])
    base = []
    for i, (o, u, v) in enumerate(geom(s.id)):
        corner = lo + (np.array(o) - [-2, -5, 0]) * ratio
        if s.id == "blocked" and i == 6:
            corner[0] = s.screen_x_m if s.screen_x_m is not None else 5
        base.append(
            [corner.tolist(), (np.array(u) * ratio).tolist(), (np.array(v) * ratio).tolist()]
        )
    default = s.material or MaterialSpec()
    groups = [(base, default)] if base else []
    for w in s.surfaces:
        a, b = np.array(w.corners_m)
        i, j = np.flatnonzero(b - a)
        u, v = np.zeros(3), np.zeros(3)
        u[i], v[j] = (b - a)[i], (b - a)[j]
        groups.append(([[a.tolist(), u.tolist(), v.tolist()]], w.material or default))
    return groups
