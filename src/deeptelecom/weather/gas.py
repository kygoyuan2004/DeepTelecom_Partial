# Adapted and formatted for DeepTelecom Platform from Partial 9fee67c (Apache-2.0).
"""ITU-R P.676-13 Annex 1, §1. Local attenuation, including both continua."""

import numpy as np

from ._spectra import OXYGEN, WATER_VAPOR
from ._units import frequency_ghz, validated


def _line_shape(f, center, width, delta=0.0):
    """Eq. (5), including the negative-frequency contribution."""
    minus, plus = center - f, center + f
    return (
        f
        / center
        * (
            (width - delta * minus) / (minus**2 + width**2)
            + (width - delta * plus) / (plus**2 + width**2)
        )
    )


def _dry(f, theta, p, e):
    # Eqs. (3), (6a), (6b), (7). The last axis indexes the 44 oxygen lines.
    center, a1, a2, a3, a4, a5, a6 = OXYGEN.T
    strength = a1 * 1e-7 * p * theta**3 * np.exp(a2 * (1 - theta))
    width = a3 * 1e-4 * (p * theta ** (0.8 - a4) + 1.1 * e * theta)
    width = np.sqrt(width**2 + 2.25e-6)
    delta = (a5 + a6 * theta) * 1e-4 * (p + e) * theta**0.8
    lines = np.sum(strength * _line_shape(f, center, width, delta), axis=-1)

    # Eqs. (8) and (9). Debye absorption plus pressure-induced nitrogen.
    d = 5.6e-4 * (p + e) * theta**0.8
    continuum = (
        f
        * p
        * theta**2
        * (6.14e-5 * d / (d**2 + f**2) + 1.4e-12 * p * theta**1.5 / (1 + 1.9e-5 * f**1.5))
    )
    return 0.1820 * f[..., 0] * (lines + continuum[..., 0])


def _wet(f, theta, p, e):
    # The last of the 35 rows is the 1780 GHz wet-continuum pseudo-line.
    center, b1, b2, b3, b4, b5, b6 = WATER_VAPOR.T
    strength = b1 * 1e-1 * e * theta**3.5 * np.exp(b2 * (1 - theta))
    width = b3 * 1e-4 * (p * theta**b4 + b5 * e * theta**b6)
    width = 0.535 * width + np.sqrt(0.217 * width**2 + 2.1316e-12 * center**2 / theta)
    lines = np.sum(strength * _line_shape(f, center, width), axis=-1)
    return 0.1820 * f[..., 0] * lines


def gas_components_from_dry(frequency_hz, temperature_k, dry_pressure_hpa, vapor_pressure_hpa):
    """Return (dry air, water vapor) in dB/km using the two partial pressures."""
    f = frequency_ghz(frequency_hz)
    t = validated("temperature_k", temperature_k, positive=True)
    p = validated("dry_pressure_hpa", dry_pressure_hpa, positive=True)
    e = validated("vapor_pressure_hpa", vapor_pressure_hpa, nonnegative=True)
    # Append the spectral axis without expanding a constant atmosphere over f.
    args = (f[..., None], 300.0 / t[..., None], p[..., None], e[..., None])
    return _dry(*args), _wet(*args)


def gas_components(
    frequency_hz, temperature_k=288.15, pressure_hpa=1013.25, water_vapor_density_g_m3=7.5
):
    """Return (dry air, water vapor) in dB/km. pressure_hpa is TOTAL pressure."""
    t = validated("temperature_k", temperature_k, positive=True)
    total = validated("pressure_hpa", pressure_hpa, positive=True)
    rho = validated("water_vapor_density_g_m3", water_vapor_density_g_m3, nonnegative=True)
    e = rho * t / 216.7  # Eq. (4)
    return gas_components_from_dry(frequency_hz, t, total - e, e)


def gas_specific_attenuation(
    frequency_hz, temperature_k=288.15, pressure_hpa=1013.25, water_vapor_density_g_m3=7.5
):
    """Total gaseous attenuation in dB/km at 1–1000 GHz, using total pressure."""
    dry, wet = gas_components(frequency_hz, temperature_k, pressure_hpa, water_vapor_density_g_m3)
    return dry + wet
