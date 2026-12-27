"""Scalar uniform ITU weather for config-v1. All angles use degrees from horizontal."""

from typing import Literal

from pydantic import Field, model_validator

from deeptelecom.base import Strict


class WeatherConfig(Strict):
    enabled: bool = False
    model: Literal["itu"] = "itu"
    spatial_mode: Literal["uniform"] = "uniform"
    gas_enabled: bool = True
    rain_enabled: bool = True
    fog_enabled: bool = True
    temperature_k: float = Field(288.15, ge=180, le=350)
    pressure_hpa: float = Field(1013.25, gt=0, le=1200, description="Total air pressure")
    water_vapor_density_g_m3: float = Field(7.5, ge=0, le=100)
    rain_rate_mm_h: float = Field(0.0, ge=0, le=1000)
    liquid_water_density_g_m3: float = Field(0.0, ge=0, le=10)
    liquid_water_temperature_k: float = Field(288.15, ge=233.15, le=333.15)
    polarization_tilt_deg: float = Field(0.0, ge=-90, le=90, description="H=0, V=90, circular=45")
    elevation_mode: Literal["auto", "fixed"] = "fixed"
    elevation_deg: float = Field(0.0, ge=-90, le=90)
    exposure_fraction: float = Field(
        1.0, ge=0, le=1, description="Fraction of path in the specified medium"
    )

    @model_validator(mode="after")
    def consistency(self) -> "WeatherConfig":
        if self.pressure_hpa <= self.water_vapor_density_g_m3 * self.temperature_k / 216.7:
            raise ValueError("Total pressure must exceed partial water vapour pressure")
        if self.elevation_mode == "auto" and self.elevation_deg != 0:
            raise ValueError("Auto elevation requires geometry. Remove the fixed elevation")
        if self.rain_rate_mm_h and not (self.enabled and self.rain_enabled):
            raise ValueError("Nonzero rain requires enabled weather and rain")
        if self.liquid_water_density_g_m3 and not (self.enabled and self.fog_enabled):
            raise ValueError("Nonzero liquid water requires enabled weather and fog")
        if self.enabled and not any((self.gas_enabled, self.rain_enabled, self.fog_enabled)):
            raise ValueError("Select at least one weather mechanism")
        return self
