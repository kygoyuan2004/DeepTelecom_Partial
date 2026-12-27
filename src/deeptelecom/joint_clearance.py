"""Continuous clearance bounds for moving rectangular apertures."""

import numpy as np

from .config import CITIES
from .layout import bounds
from .ris import _basis
from .ris_visibility import screens


def _separated(offset, du, dv, half, axis, gap):
    # A separating direction proves distance greater than the entire step's travel bound.
    a = np.broadcast_to(axis, offset.shape)
    norm = np.linalg.norm(a, axis=-1)
    distance = np.abs((offset * a).sum(-1))
    radius = np.abs((du * a).sum(-1)) + np.abs((dv * a).sum(-1)) + (np.abs(a) * half).sum(-1)
    return (norm > 1e-12) & (distance > radius + gap * norm)


def swept_panel(c, centre, rotation, bound):
    """Bound motion between slow-time samples without inflating a wall-mounted panel to a sphere."""
    p = c.link.ris
    s = c.link.scene
    u, v = _basis(p)
    du, dv = (
        rotation @ u * (p.columns * p.spacing_m / 2),
        rotation @ v * (p.rows * p.row_pitch_m / 2),
    )
    normal = rotation @ np.array(p.normal)
    gap = bound / c.radar_rate_hz + 1e-8
    size = abs(du) + abs(dv)
    lower, upper = centre - size, centre + size
    if s.id not in ("outdoor", *CITIES):
        lo, hi = bounds(s)
        if np.any(lower < lo + gap) or np.any(upper > hi - gap):
            raise ValueError("moving panel lacks room clearance between samples")
    elif np.min(lower[:, 2]) <= gap:
        raise ValueError("moving panel lacks ground clearance between samples")
    axes = np.eye(3)
    for a, b in screens(s):
        possible = np.all((lower <= b + gap) & (upper >= a - gap), axis=1)
        if not possible.any():
            continue
        offset = centre[possible] - (a + b) / 2
        x, y, z = du[possible], dv[possible], normal[possible]
        half = (b - a) / 2
        separated = np.zeros(len(x), bool)
        for direction in (x, y, z):
            separated |= _separated(offset, x, y, half, direction, gap)
            for axis in axes:
                separated |= _separated(offset, x, y, half, np.cross(direction, axis), gap)
        if not separated.all():
            raise ValueError("moving panel intersects or lacks clearance from a screen")
