# Adapted and formatted for DeepTelecom Platform from Partial 9fee67c (Apache-2.0).
"""Input checks and the single frequency conversion for the ITU-R formulas."""

import numpy as np


def validated(name, value, *, positive=False, nonnegative=False):
    """Return finite real-valued float64 inputs without guessing units."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numeric values")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    if nonnegative and np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    return array


def frequency_ghz(frequency_hz, maximum=1000):
    """Convert Hz to GHz inside the model's inclusive frequency bounds."""
    f = validated("frequency_hz", frequency_hz)
    if np.any((f < 1e9) | (f > maximum * 1e9)):
        raise ValueError(f"frequency_hz must be in [1, {maximum}] GHz, expressed in Hz")
    return f / 1e9
