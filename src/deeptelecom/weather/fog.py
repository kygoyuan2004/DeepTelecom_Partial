# Adapted and formatted for DeepTelecom Platform from Partial 9fee67c (Apache-2.0).
"""ITU-R P.840-9 Annex 1, §§1–2. Local small-droplet attenuation."""

from ._units import frequency_ghz, validated


def liquid_water_coefficient(frequency_hz, liquid_water_temperature_k=288.15):
    """Double-Debye K_l in (dB/km)/(g/m³), limited to 1–200 GHz."""
    f = frequency_ghz(frequency_hz, maximum=200)
    t = validated("liquid_water_temperature_k", liquid_water_temperature_k, positive=True)
    # Eqs. (6)–(10): dielectric constants and relaxation frequencies in GHz.
    u = 300.0 / t - 1
    eps0 = 77.66 + 103.3 * u
    eps1, eps2 = 0.0671 * eps0, 3.52
    fp = 20.20 - 146 * u + 316 * u**2
    fs = 39.8 * fp
    # Eqs. (2)–(5): real and positive loss components of permittivity.
    x, y = f / fp, f / fs
    a = (eps0 - eps1) / (1 + x**2)
    b = (eps1 - eps2) / (1 + y**2)
    real, loss = a + b + eps2, x * a + y * b
    eta = (2 + real) / loss
    return 0.819 * f / (loss * (1 + eta**2))


def fog_specific_attenuation(
    frequency_hz, liquid_water_density_g_m3, liquid_water_temperature_k=288.15
):
    """Local cloud or fog attenuation in dB/km for the supplied liquid density."""
    density = validated("liquid_water_density_g_m3", liquid_water_density_g_m3, nonnegative=True)
    return liquid_water_coefficient(frequency_hz, liquid_water_temperature_k) * density
