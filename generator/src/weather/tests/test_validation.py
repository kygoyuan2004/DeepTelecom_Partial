import csv

import numpy as np
import pytest

from weather import validation
from weather.gas import gas_specific_attenuation
from weather.rain import rain_coefficients, rain_specific_attenuation


def test_full_offline_validation(tmp_path):
    summary = validation.run(tmp_path)
    assert summary["formula_failures"] == 0
    assert summary["formula_checks"] == 1614 + 1600
    assert summary["table5_checks"] == 464
    # Pin the known discrepancies to catch newly introduced regressions. These
    # three comparisons retain FAIL in the results, irrespective of pytest.
    with (tmp_path / "validation_failures.csv").open(encoding="utf-8") as stream:
        mismatches = [(r["source"], r["quantity"], float(r["ghz"])) for r in csv.DictReader(stream)]
    assert mismatches == [(validation.TABLE, "alpha_v", f) for f in (4, 37, 66)]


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
