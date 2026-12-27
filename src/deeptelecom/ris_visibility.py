"""Geometric visibility for a single co-polar panel in a procedural scene."""

from __future__ import annotations

from contextvars import ContextVar

import numpy as np

from .layout import bounds

_overlay = ContextVar("joint_opaque_mesh", default=None)


def screens(scene):
    if scene.id == "blocked":
        low, high = bounds(scene)
        low[0] = high[0] = 5 if scene.screen_x_m is None else scene.screen_x_m
        yield low, high
    for wall in scene.surfaces:
        yield np.asarray(wall.corners_m, float)


def visible(scene, start, end):
    """Broadcast segment endpoints. A grazing touch on a screen edge counts as blocked."""
    overlay = _overlay.get()
    if overlay is not None:
        return overlay(start, end)
    shape = np.broadcast_shapes(np.shape(start), np.shape(end))[:-1]
    clear = np.ones(shape, dtype=bool)
    if not scene.surfaces and scene.id != "blocked":
        return clear
    a, b = np.asarray(start, float), np.asarray(end, float)
    for low, high in screens(scene):
        axis = int(np.flatnonzero(low == high)[0])
        denom = b[..., axis] - a[..., axis]
        changes = denom != 0
        t = np.divide(low[axis] - a[..., axis], denom, where=changes, out=np.zeros(shape))
        hit = changes & (t > 0) & (t < 1) & clear
        coplanar = (~changes) & (a[..., axis] == low[axis]) & clear
        entry = np.zeros(shape)
        exit_at = np.ones(shape)
        for k in range(3):
            if k == axis:
                continue
            diff = b[..., k] - a[..., k]
            coord = a[..., k] + diff * t
            hit &= (coord >= low[k] - 1e-10) & (coord <= high[k] + 1e-10)
            if coplanar.any():
                parallel = diff == 0
                coplanar &= (~parallel) | ((a[..., k] >= low[k]) & (a[..., k] <= high[k]))
                bound1 = np.divide(low[k] - a[..., k], diff, where=~parallel, out=np.zeros(shape))
                bound2 = np.divide(high[k] - a[..., k], diff, where=~parallel, out=np.ones(shape))
                entry = np.maximum(entry, np.minimum(bound1, bound2))
                exit_at = np.minimum(exit_at, np.maximum(bound1, bound2))
        hit |= coplanar & (entry <= exit_at) & (exit_at > 0) & (entry < 1)
        clear &= ~hit
    return clear


def check_scene(c, panel_corners, points):
    """Reject ambiguous intersections between the rectangular panel and room partitions."""
    s = c.scene
    if s.material is not None or any(w.material is not None for w in s.surfaces):
        raise ValueError("RIS visibility accepts opaque screens only, without material properties")
    if s.id != "outdoor":
        lo, hi = bounds(s)
        if (
            np.any(points <= lo)
            or np.any(points >= hi)
            or np.any(panel_corners < lo)
            or np.any(panel_corners > hi)
        ):
            raise ValueError("RIS aperture, ports, focus or observation cut outside room")
    elif np.min(panel_corners[:, 2]) < 0:
        raise ValueError("RIS aperture extends below ground")
    for low, high in screens(s):
        if np.any(np.all((low - 1e-8 <= points) & (points <= high + 1e-8), axis=-1)):
            raise ValueError("port, focus or coverage cut lies on a screen")
        # Separating-axis test for two 3D rectangles, including the coplanar case.
        axes = np.eye(3)
        wall_edges = axes[high != low]
        panel_edges = panel_corners[[1, 3]] - panel_corners[0]
        directions = np.concatenate([wall_edges, panel_edges])
        normal = np.asarray(c.ris.normal)
        candidates = [normal, axes[np.flatnonzero(high == low)[0]]]
        candidates.extend(np.cross(a, b) for a in directions for b in directions)
        candidates.extend(np.cross(normal, edge) for edge in directions)
        centre = (low + high) / 2
        for axis in candidates:
            length = np.linalg.norm(axis)
            if length < 1e-12:
                continue
            axis = axis / length
            projected = (panel_corners - centre) @ axis
            half = np.abs(axis) @ ((high - low) / 2)
            if projected.min() > half + 1e-9 or projected.max() < -half - 1e-9:
                break
        else:
            raise ValueError("RIS aperture intersects an opaque screen")
