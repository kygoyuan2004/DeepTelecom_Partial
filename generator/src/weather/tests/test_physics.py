"""Offline regression and physical checks for the SI-facing CPU models."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from weather.config import WeatherConfig
from weather.fog import fog_specific_attenuation, liquid_water_coefficient
from weather.gas import gas_components, gas_components_from_dry, gas_specific_attenuation
from weather.model import compute_weather_grid, path_attenuation_db, specific_attenuation
from weather.rain import rain_coefficients, rain_specific_attenuation


F = np.array([1, 3.5, 22.235, 28, 60, 118.75, 183.31, 200]) * 1e9
MIXED = WeatherConfig(enabled=True, rain_rate_mm_h=25, liquid_water_density_g_m3=0.05)


def test_dry_and_total_pressure_conventions():
    # ITU-R P.676-13 SpAtt. The 1013.25 hPa input here is dry pressure.
    f = np.array([10, 12, 20, 60]) * 1e9
    e = 7.5 * 288.15 / 216.7
    dry, wet = gas_components_from_dry(f, 288.15, 1013.25, e)
    assert_allclose(dry[-1], 14.6234748, rtol=1e-7)
    assert_allclose((dry + wet)[:3], [0.01419854, 0.01823365, 0.10893086], rtol=0, atol=5e-9)
    assert_allclose(gas_components(f, pressure_hpa=1013.25 + e), (dry, wet), rtol=1e-14)
    assert_array_equal(gas_components(f, water_vapor_density_g_m3=0)[1], 0)


@pytest.mark.parametrize("ghz,offset,component", [(22.235, 4, 1), (60, 8, 0),
                                                 (118.75, 4, 0), (183.31, 8, 1)])
def test_absorption_features(ghz, offset, component):
    # Blended lines need not have their maximum exactly at the line center.
    values = gas_components((ghz + np.array([-offset, 0, offset])) * 1e9)[component]
    assert values[1] > max(values[0], values[2])


def test_legacy_config_and_clear_air():
    legacy = WeatherConfig.from_simulation({"frequency_hz": 28e9})
    assert_array_equal(specific_attenuation(F, legacy).total, 0)
    assert_array_equal(specific_attenuation(F, replace(MIXED, enabled=False)).total, 0)
    clear = specific_attenuation(F, WeatherConfig(enabled=True))
    assert np.all(clear.gas > 0)
    assert_array_equal(clear.rain, 0)
    assert_array_equal(clear.fog, 0)
    assert_array_equal(clear.total, gas_specific_attenuation(F))


def test_weather_intensity():
    rain = rain_specific_attenuation(F, np.array([0, 5, 25, 50, 150])[:, None])
    assert_array_equal(rain[0], 0)
    assert np.all(np.diff(rain, axis=0) > 0)
    fog = fog_specific_attenuation(F, np.array([0, 0.05, 0.5])[:, None])
    assert_array_equal(fog[0], 0)
    assert_allclose(fog[2], 10 * fog[1], rtol=1e-14)


def test_rain_polarization_and_elevation():
    # P.838-3 Table 5, 28 GHz, printed to four decimal places.
    kh, ah = rain_coefficients(28e9, 0, 0)
    kv, av = rain_coefficients(28e9, 0, 90)
    assert_allclose([kh, ah, kv, av], [0.2051, 0.9679, 0.1964, 0.9277], rtol=0, atol=5e-5)
    # At 60° elevation and 30° tilt, the horizontal weight is 9/16.
    k, alpha = rain_coefficients(28e9, 60, 30)
    assert_allclose([k, k * alpha], [(9 * kh + 7 * kv) / 16, (9 * kh * ah + 7 * kv * av) / 16])
    assert_allclose(rain_coefficients(F, -60, 210), rain_coefficients(F, 60, 30))
    assert_allclose(rain_coefficients(F, 90, 0), rain_coefficients(F, 0, 45))


def test_uniform_loss_exposure_and_zero_length():
    gamma = specific_attenuation(F, MIXED)
    distances = np.array([0, 10, 100, 500, 1000, 2000])[:, None]
    loss = path_attenuation_db(F, distances, MIXED)
    assert np.all(np.array(loss) >= 0)
    assert_array_equal(loss.total[0], 0)
    assert_allclose(loss.total, gamma.total * distances / 1000, rtol=1e-14)
    exposed = path_attenuation_db(F, 1000, MIXED, exposure=(1, 0, 0.5))
    assert_allclose(exposed.total, gamma.gas + 0.5 * gamma.fog)


def test_segment_sum_and_fixed_elevation():
    angles, lengths = [0, 60], [200, 800]
    seg = path_attenuation_db(28e9, lengths, MIXED, elevation_deg=angles, segment_axis=-1)
    h, v = rain_specific_attenuation(28e9, 25, angles)
    assert_allclose(seg.rain, 0.2 * h + 0.8 * v)
    fixed = replace(MIXED, elevation_mode="fixed", elevation_deg=60)
    assert_allclose(path_attenuation_db(28e9, lengths, fixed, elevation_deg=angles,
                                        segment_axis=-1).rain, v)


def test_batch_matches_scalar_and_grid():
    configs = [MIXED, replace(MIXED, temperature_k=278, pressure_hpa=900, rain_rate_mm_h=5)]
    batch = replace(MIXED, temperature_k=[[288.15], [278]], pressure_hpa=[[1013.25], [900]],
                    rain_rate_mm_h=[[25], [5]])
    result = specific_attenuation(F, batch)
    expected = [[specific_attenuation(f, cfg).total for f in F] for cfg in configs]
    assert_allclose(result.total, expected, rtol=1e-14)
    assert_allclose(result, compute_weather_grid(F, configs), rtol=1e-14)
    assert result.total.dtype == np.float64
    grid = compute_weather_grid(28e9, [WeatherConfig(), MIXED], elevation_deg=[0, 90])
    assert grid.total.shape == (2, 2)
    assert_array_equal(grid.total[0], 0)
    assert_allclose(grid.rain[1], rain_specific_attenuation(28e9, 25, [0, 90]))


def test_cache_keys_and_results():
    for cfg in (MIXED, replace(MIXED, temperature_k=275), replace(MIXED, pressure_hpa=800),
                replace(MIXED, water_vapor_density_g_m3=0), MIXED):
        for f in (28e9, 60e9):
            assert_array_equal(specific_attenuation(f, cfg, cache=True),
                               specific_attenuation(f, cfg, cache=False))


@pytest.mark.parametrize("model,upper_hz", [(gas_specific_attenuation, 1e12),
                                          (rain_coefficients, 1e12),
                                          (liquid_water_coefficient, 200e9)])
def test_frequency_bounds_and_units(model, upper_hz):
    assert np.all(np.isfinite(model([1e9, upper_hz])))
    for bad in (28, np.nextafter(1e9, 0), np.nextafter(upper_hz, np.inf), np.nan, np.inf, 1j):
        with pytest.raises(ValueError):
            model(bad)


def test_active_mechanisms_determine_frequency_range():
    with pytest.raises(ValueError):
        specific_attenuation(201e9, WeatherConfig(enabled=True))
    assert specific_attenuation(350e9, replace(MIXED, fog_enabled=False)).total > 0


@pytest.mark.parametrize("kwargs", [
    {"temperature_k": 0}, {"pressure_hpa": 2}, {"water_vapor_density_g_m3": -1},
    {"liquid_water_density_g_m3": np.nan}, {"liquid_water_temperature_k": -1},
    {"rain_rate_mm_h": [-1, 2]}, {"polarization_tilt_deg": np.inf},
    {"elevation_deg": 91}, {"elevation_mode": "guess"}, {"spatial_mode": "unknown"},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WeatherConfig(**kwargs)


def test_invalid_standalone_inputs():
    with pytest.raises(ValueError):
        gas_specific_attenuation(28e9, pressure_hpa=1)
    with pytest.raises(ValueError):
        fog_specific_attenuation(28e9, -0.1)
    with pytest.raises(ValueError):
        rain_specific_attenuation(28e9, -1)
    with pytest.raises(ValueError):
        rain_coefficients(28e9, elevation_deg=-91)
    with pytest.raises(ValueError):
        path_attenuation_db(28e9, -1, MIXED)
    with pytest.raises(ValueError):
        path_attenuation_db(28e9, 1, MIXED, exposure=(1, 1.1, 0))
