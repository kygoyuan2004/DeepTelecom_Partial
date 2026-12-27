# Adapted and formatted for DeepTelecom Platform from Partial 9fee67c (Apache-2.0).
"""ITU-R P.838-3. Instantaneous rain attenuation for linear or circular polarization."""

import numpy as np

from ._units import frequency_ghz, validated

# Tables 1–4: each fit is (m, c, rows of a_j, b_j, c_j).
_LOG_K_H = (
    -0.18961,
    0.71147,
    (
        (-5.33980, -0.10008, 1.13098),
        (-0.35351, 1.26970, 0.45400),
        (-0.23789, 0.86036, 0.15354),
        (-0.94158, 0.64552, 0.16817),
    ),
)
_LOG_K_V = (
    -0.16398,
    0.63297,
    (
        (-3.80595, 0.56934, 0.81061),
        (-3.44965, -0.22911, 0.51059),
        (-0.39902, 0.73042, 0.11899),
        (0.50167, 1.07319, 0.27195),
    ),
)
_ALPHA_H = (
    0.67849,
    -1.95537,
    (
        (-0.14318, 1.82442, -0.55187),
        (0.29591, 0.77564, 0.19822),
        (0.32177, 0.63773, 0.13164),
        (-5.37610, -0.96230, 1.47828),
        (16.1721, -3.29980, 3.43990),
    ),
)
_ALPHA_V = (
    -0.053739,
    0.83433,
    (
        (-0.07771, 2.33840, -0.76284),
        (0.56727, 0.95545, 0.54039),
        (-0.20238, 1.14520, 0.26809),
        (-48.2991, 0.791669, 0.116226),
        (48.5833, 0.791459, 0.116479),
    ),
)


def _fit(x, coefficients):
    m, c, rows = coefficients
    return sum(a * np.exp(-(((x - b) / width) ** 2)) for a, b, width in rows) + m * x + c


def rain_coefficients(frequency_hz, elevation_deg=0.0, polarization_tilt_deg=0.0):
    """Return (k, alpha). Elevation and tilt are in degrees relative to horizontal.

    Tilt 0° gives H, 90° gives V, and 45° also describes circular polarization.
    """
    x = np.log10(frequency_ghz(frequency_hz))
    elevation = validated("elevation_deg", elevation_deg)
    tilt = validated("polarization_tilt_deg", polarization_tilt_deg)
    if np.any(np.abs(elevation) > 90):
        raise ValueError("elevation_deg must be in [-90, 90]")

    # Eqs. (2) and (3) use log10(k) but alpha directly.
    kh, kv = 10 ** _fit(x, _LOG_K_H), 10 ** _fit(x, _LOG_K_V)
    ah, av = _fit(x, _ALPHA_H), _fit(x, _ALPHA_V)
    # Eqs. (4) and (5) combine k and k*alpha with the same angular weight.
    w = np.cos(np.deg2rad(elevation)) ** 2 * np.cos(2 * np.deg2rad(tilt))
    k = (kh + kv + (kh - kv) * w) / 2
    alpha = (kh * ah + kv * av + (kh * ah - kv * av) * w) / (2 * k)
    return k, alpha


def rain_specific_attenuation(
    frequency_hz, rain_rate_mm_h, elevation_deg=0.0, polarization_tilt_deg=0.0
):
    """Rain attenuation in dB/km at 1–1000 GHz, with no path reduction factor."""
    rate = validated("rain_rate_mm_h", rain_rate_mm_h, nonnegative=True)
    k, alpha = rain_coefficients(frequency_hz, elevation_deg, polarization_tilt_deg)
    return k * rate**alpha
