"""Uniform ITU atmospheric attenuation. See docs/weather.md for applicability."""

import numpy as np

from .config import WeatherConfig
from .model import compute_weather_grid, path_attenuation_db, specific_attenuation

__all__ = [
    "WeatherConfig",
    "compute_weather_grid",
    "loss_db",
    "path_attenuation_db",
    "specific_attenuation",
]


def loss_db(
    weather: WeatherConfig,
    frequency_hz: float,
    length_m: np.ndarray,
    elevation_deg: np.ndarray | float | None = None,
) -> np.ndarray:
    """One-way loss per path. Apply once to a raw field with 10**(-loss/20)."""
    if elevation_deg is None and weather.elevation_mode == "auto" and weather.rain_rate_mm_h:
        raise ValueError("Rain with auto elevation needs path geometry or a fixed elevation_deg")
    return np.asarray(
        path_attenuation_db(
            frequency_hz,
            length_m,
            weather,
            elevation_deg=0 if elevation_deg is None else elevation_deg,
        ).total
    )
