import csv

import numpy as np
import pytest

from weather import validation
from weather.gas import gas_components, gas_specific_attenuation
from weather.rain import rain_coefficients, rain_specific_attenuation


def test_full_offline_validation(tmp_path):
    summary = validation.run(tmp_path)
    assert summary["formula_failures"] == 0
    assert summary["formula_checks"] == 1614 + 1600
    assert summary["table5_checks"] == 464
    # Pin the known discrepancies to catch newly introduced regressions. These
    # three comparisons retain FAIL in the results, irrespective of pytest.
    with (tmp_path / "validation_failures.csv").open(encoding="utf-8") as stream:
        failures = list(csv.DictReader(stream))
    mismatches = [(r["source"], r["quantity"], float(r["ghz"])) for r in failures]
    assert mismatches == [(validation.TABLE, "alpha_v", f) for f in (4, 37, 66)]
    assert summary["table5_status"] == "FAIL"
    assert summary["table5_regression_ok"]


@pytest.mark.parametrize("ghz", [4, 67])  # Increased known residual vs. new discrepancy.
def test_table5_regression_fails_validation(tmp_path, monkeypatch, ghz):
    def altered_coefficients(f, elevation=0, tilt=0):
        k, alpha = rain_coefficients(f, elevation, tilt)
        return k, alpha + 0.1 * ((f == ghz * 1e9) & (tilt == 90))

    monkeypatch.setattr(validation, "rain_coefficients", altered_coefficients)
    with pytest.raises(AssertionError, match="Table 5"):
        validation.run(tmp_path)


# ITU-R SG3 Rev 8.3.1 (references/validation/sources.json), P.676-13 A_Gas_A1_2.2.1a.
# C23 = 28 GHz. M:O give total pressure, temperature and density. W:Y give dry, wet and total dB/km.
@pytest.mark.parametrize("total_hpa,temp_k,rho_g_m3,expected", [
    (1013.2439934445522, 288.14967500000256, 7.4998125023437305,
     (0.018331839318012747, 0.08251160823440566, 0.1008434475524184)),
    (683.9745805125233, 267.38998505330613, 1.5176696649277726,
     (0.01043208285890311, 0.012975305149212971, 0.023407388008116082)),
    (31.24186962508998, 220.23711299349236, 6.148022061982844e-05,
     (3.804039423079048e-05, 3.429779609546453e-08, 3.807469202688594e-05)),
], ids=["row-23", "row-600", "row-800"])
def test_gas_at_different_atmospheric_layers(total_hpa, temp_k, rho_g_m3, expected):
    dry, wet = gas_components(28e9, temp_k, total_hpa, rho_g_m3)
    total = gas_specific_attenuation(28e9, temp_k, total_hpa, rho_g_m3)
    np.testing.assert_allclose((dry, wet, total), expected, rtol=1e-12, atol=0)


def test_pressure_is_total_in_public_api():
    detail = validation._read("gas_detail")
    p, e, t, rho = (detail[k] for k in ("p_hpa", "e_hpa", "temp_k", "rho_g_m3"))
    np.testing.assert_allclose(e, rho * t / 216.7, rtol=1e-14)
    actual = gas_specific_attenuation(detail["ghz"] * 1e9, t, p + e, rho)
    np.testing.assert_allclose(actual, detail["dry_db_km"] + detail["wet_db_km"], rtol=1e-12)
    assert not np.allclose(actual, gas_specific_attenuation(detail["ghz"] * 1e9, t, p, rho))


def test_rain_table_5_at_28_ghz():
    k, alpha = rain_coefficients(28e9)
    assert k == pytest.approx(0.2051, abs=0.00005)
    assert alpha == pytest.approx(0.9679, abs=0.00005)
    assert rain_specific_attenuation(28e9, 25) == pytest.approx(4.62, abs=0.005)


def test_cloud_sheet_permittivity_and_coefficient():
    data = validation._read("cloud")
    np.testing.assert_allclose((2 + data["eps_real"]) / data["eps_imag"], data["eta"], rtol=1e-14)
    local = 0.819 * data["ghz"] / (data["eps_imag"] * (1 + data["eta"]**2))
    np.testing.assert_allclose(local, validation._complex_debye(data["ghz"], 273.75), rtol=1e-14)
    assert np.all(abs(local - data["mass_coeff_db_m2_kg"]) > 0.001)


def test_failed_validation_writes_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "gas_specific_attenuation",
                        lambda f, *args: np.zeros_like(f))
    with pytest.raises(AssertionError, match="Formula validation failed"):
        validation.run(tmp_path)
    with (tmp_path / "validation_failures.csv").open(encoding="utf-8") as stream:
        assert sum(row["quantity"] == "total_db_km" for row in csv.DictReader(stream)) == 350
