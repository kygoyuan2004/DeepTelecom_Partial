# Adapted and formatted for DeepTelecom Platform from Partial 9fee67c (Apache-2.0).
"""Uniform, local ITU attenuation. All exposed lengths are in metres."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ._units import validated
from .config import WeatherConfig
from .fog import fog_specific_attenuation
from .gas import gas_specific_attenuation
from .rain import rain_specific_attenuation


class Attenuation(NamedTuple):
    gas: np.ndarray
    rain: np.ndarray
    fog: np.ndarray

    @property
    def total(self):
        return self.gas + self.rain + self.fog


@lru_cache(maxsize=256)
def _scalar_gas(f, t, p, rho):
    return float(gas_specific_attenuation(f, t, p, rho))


def specific_attenuation(frequency_hz, config=None, *, elevation_deg=0.0, cache=True):
    """Return gas, rain, fog and .total in dB/km. Point queries default to horizontal."""
    cfg = config if config is not None else WeatherConfig()
    f = validated("frequency_hz", frequency_hz, positive=True)
    angle = cfg.elevation_deg if cfg.elevation_mode == "fixed" else elevation_deg
    zero = np.zeros_like(f, dtype=np.float64)
    gas = rain = fog = zero
    if cfg.enabled and cfg.gas_enabled:
        args = (f, cfg.temperature_k, cfg.pressure_hpa, cfg.water_vapor_density_g_m3)
        if cache and all(np.ndim(arg) == 0 for arg in args):
            gas = _scalar_gas(*map(float, args))
        else:
            gas = gas_specific_attenuation(*args)
    if cfg.enabled and cfg.rain_enabled:
        rain = rain_specific_attenuation(f, cfg.rain_rate_mm_h, angle, cfg.polarization_tilt_deg)
    if cfg.enabled and cfg.fog_enabled:
        fog = fog_specific_attenuation(
            f, cfg.liquid_water_density_g_m3, cfg.liquid_water_temperature_k
        )
    return Attenuation(*np.broadcast_arrays(gas, rain, fog))


def path_attenuation_db(
    frequency_hz,
    length_m,
    config=None,
    *,
    elevation_deg=0.0,
    exposure=None,
    segment_axis=None,
    cache=True,
):
    """One result per length, or sum along segment_axis. Exposure is (gas, rain, fog)
    as separate fractions in [0,1] of each segment. Defaults use config.exposure_fraction.
    """
    km = validated("length_m", length_m, nonnegative=True) / 1000.0
    fraction = config.exposure_fraction if config is not None else 1.0
    if exposure is None:
        exposure = (fraction,) * 3
    elif fraction != 1.0:
        raise ValueError("Use either exposure_fraction or per-segment exposure")
    if len(exposure) != 3:
        raise ValueError("Provide gas, rain and fog exposure separately")
    gamma = specific_attenuation(frequency_hz, config, elevation_deg=elevation_deg, cache=cache)
    losses = []
    for coefficient, fraction in zip(gamma, exposure, strict=False):
        fraction = validated("exposure", fraction, nonnegative=True)
        if np.any(fraction > 1):
            raise ValueError("exposure fraction exceeds 1")
        losses.append(km * fraction * coefficient)
    parts = np.broadcast_arrays(*losses)
    if segment_axis is not None:
        parts = [part.sum(axis=segment_axis) for part in parts]
    return Attenuation(*parts)


def compute_weather_grid(frequency_hz, configs, *, elevation_deg=0.0):
    """Stack a sequence of scalar scenarios along axis 0, followed by frequency axes."""
    rows = [specific_attenuation(frequency_hz, cfg, elevation_deg=elevation_deg) for cfg in configs]
    if not rows:
        raise ValueError("At least one scenario is required")
    return Attenuation(
        *(np.stack(np.broadcast_arrays(*items)) for items in zip(*rows, strict=False))
    )
