"""SI interface except for conventional meteorological units in field names."""
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._units import validated


@dataclass(frozen=True)
class WeatherConfig:
    """Scalars or broadcast-compatible arrays. Pressure is total, tilt is from H."""
    enabled: bool = False
    gas_enabled: bool = True
    rain_enabled: bool = True
    fog_enabled: bool = True
    temperature_k: float = 288.15
    pressure_hpa: float = 1013.25
    water_vapor_density_g_m3: float = 7.5
    rain_rate_mm_h: float = 0.0
    liquid_water_density_g_m3: float = 0.0
    liquid_water_temperature_k: float = 288.15
    polarization_tilt_deg: float = 0.0
    elevation_mode: Literal["auto", "fixed"] = "auto"
    elevation_deg: float = 0.0
    model: str = "itu"
    spatial_mode: str = "uniform"

    def __post_init__(self):
        if (self.model, self.spatial_mode) != ("itu", "uniform"):
            raise ValueError("Only uniform ITU weather is implemented")
        if self.elevation_mode not in ("auto", "fixed"):
            raise ValueError("elevation_mode must be auto or fixed")
        for key in ("enabled", "gas_enabled", "rain_enabled", "fog_enabled"):
            if type(getattr(self, key)) is not bool:
                raise TypeError(f"{key} must be a boolean")
        for key in ("temperature_k", "pressure_hpa", "liquid_water_temperature_k"):
            validated(key, getattr(self, key), positive=True)
        for key in ("rain_rate_mm_h", "water_vapor_density_g_m3", "liquid_water_density_g_m3"):
            validated(key, getattr(self, key), nonnegative=True)
        validated("polarization_tilt_deg", self.polarization_tilt_deg)
        if np.any(np.abs(validated("elevation_deg", self.elevation_deg)) > 90):
            raise ValueError("elevation_deg must be within [-90, 90]")
        e = np.asarray(self.water_vapor_density_g_m3) * np.asarray(self.temperature_k) / 216.7
        if np.any(self.pressure_hpa <= e):
            raise ValueError("total pressure must exceed water vapour partial pressure")

    @classmethod
    def from_simulation(cls, config):
        """Old project configurations have no weather block."""
        return cls(**config.get("weather", {}))
