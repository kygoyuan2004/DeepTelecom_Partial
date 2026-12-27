"""Local y-z arrays and co-polar scalar element fields in world coordinates."""

from __future__ import annotations

import numpy as np

C = 299792458.0


def rotation(orientation_rad):
    """Map a column vector from antenna to world frame, Rz(alpha) Ry(beta) Rx(gamma)."""
    a, b, g = np.asarray(orientation_rad, float)
    ca, cb, cg = np.cos([a, b, g])
    sa, sb, sg = np.sin([a, b, g])
    return (
        np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
        @ np.array([[1, 0, 0], [0, cg, -sg], [0, sg, cg]])
    )


def ports(array, node, frequency_hz: float) -> np.ndarray:
    """Absolute single-polarization port coordinates in metres, columns first."""
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("invalid array frequency")
    col, row = np.indices((array.columns, array.rows)).reshape(2, -1)
    y = (col - (array.columns - 1) / 2) * array.horizontal_spacing_lambda
    z = ((array.rows - 1) / 2 - row) * array.vertical_spacing_lambda
    xyz = np.column_stack((np.zeros_like(y), y, z)) * (C / frequency_hz)
    return xyz @ rotation(node.orientation_rad).T + node.position_m


def field(array, node, delta) -> np.ndarray:
    """Linear amplitude in directions from a device to points, shape (...,3) -> (...,)."""
    q = np.asarray(delta, float)
    if q.ndim == 0 or q.shape[-1] != 3 or not np.all(np.isfinite(q)):
        raise ValueError("expected finite xyz direction vectors")
    local = q @ rotation(node.orientation_rad)
    x, y, z = np.moveaxis(local, -1, 0)
    radial = np.hypot(x, y)
    norm = np.hypot(radial, z)
    if np.any(norm == 0):
        raise ValueError("undefined field at port location")
    match array.pattern:
        case "iso":
            return np.ones_like(norm)
        case "dipole":
            return np.sqrt(1.5) * radial / norm
        case "hw_dipole":
            # Stable even near the null: 1-|cos(theta)| = sin^2(theta)/(1+|cos(theta)|).
            sine = radial / norm
            diff = sine**2 / (1 + np.abs(z) / norm)
            return np.sqrt(1.643) * np.divide(
                np.sin(np.pi * diff / 2), sine, out=np.zeros_like(sine), where=sine > 0
            )
        case "tr38901":
            azimuth = np.arctan2(y, x)
            elevation = np.arctan2(z, radial)
            attenuation = np.minimum(30, 12 * (azimuth**2 + elevation**2) / np.deg2rad(65) ** 2)
            return 10 ** ((8 - attenuation) / 20)
        case _:
            raise ValueError("unregistered pattern")
