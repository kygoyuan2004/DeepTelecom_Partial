"""DeepTelecom weather. Frequencies in Hz, distances in metres and delays in seconds."""
from .config import WeatherConfig
from .fog import fog_specific_attenuation, liquid_water_coefficient
from .gas import gas_specific_attenuation, gas_components, gas_components_from_dry
from .model import Attenuation, compute_weather_grid, path_attenuation_db, specific_attenuation
from .rain import rain_coefficients, rain_specific_attenuation
from .sionna_adapter import apply_weather_to_cir, extract_cir
