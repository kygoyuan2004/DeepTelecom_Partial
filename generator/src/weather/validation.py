"""Offline checks against ITU-R SG3 Rev 8.3.1 and P.838-3 Table 5."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .fog import fog_specific_attenuation, liquid_water_coefficient
from .gas import gas_components_from_dry, gas_specific_attenuation
from .rain import rain_coefficients, rain_specific_attenuation


REFERENCE = Path(__file__).resolve().parent / "references" / "validation"
RTOL, ATOL = 1e-5, 1e-8
TABLE = "P.838-3 Table 5"
# Signed residuals (Table 4 fit minus Table 5 print). Keep all three as print failures.
TABLE5_ALPHA_V = {4: -5.08275158044e-5, 37: -5.04551101355e-5, 66: -5.02634573164e-5}


def _read(name):
    filename = name + ".csv"
    record = json.loads((REFERENCE / "sources.json").read_text(encoding="utf-8"))["files"][filename]
    path = REFERENCE / filename
    data = path.read_bytes().replace(b"\r\n", b"\n")  # Git on Windows may change newlines.
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Changed validation fixture: {path}")
    return np.genfromtxt(data.splitlines(), names=True, delimiter=",")


def _complex_debye(f, temp):
    """Independent complex-response form of P.840-9 Annex 1 §2, f in GHz."""
    x = 300 / temp - 1
    e0 = 77.66 + 103.3 * x
    e1 = 0.0671 * e0
    z = -1j * f / (20.20 - 146 * x + 316 * x**2)
    eps = 3.52 + (e0 - e1) / (1 + z) + (e1 - 3.52) / (1 + z / 39.8)
    return -0.819 * f * (1 / (eps + 2)).imag


def _compare(source, quantity, ghz, estimate, reference, *, rounding=None):
    """One diagnostic per value. Source index is one-based within each fixture."""
    ghz, estimate, reference = np.broadcast_arrays(ghz, estimate, reference)
    error = np.abs(estimate - reference)
    relative = np.divide(error, np.abs(reference), out=np.full_like(error, np.nan), where=reference != 0)
    limit = ATOL + RTOL * np.abs(reference) if rounding is None else rounding
    for index, (freq, calc, ref, err, rel, tol) in enumerate(
            zip(ghz.flat, estimate.flat, reference.flat, error.flat, relative.flat, limit.flat), 1):
        ok = np.isfinite(calc) and err <= tol
        reason = "" if ok else ("outside last-digit rounding interval" if rounding is not None
                                else "non-finite result or outside atol + rtol * |reference|")
        yield dict(source=source, quantity=quantity, index=index, ghz=freq, computed=calc,
                   reference=ref, abs_error=err, relative_error=rel if ref else "",
                   abs_limit=tol, status="PASS" if ok else "FAIL", reason=reason)


def _gas():
    gas = _read("gas")
    detail = _read("gas_detail")
    source = "P.676-13 SpAtt"
    # Rows 34–383 use the same atmosphere as the five examples in rows 19–28.
    p, e, temp, rho = (detail[k][0] for k in ("p_hpa", "e_hpa", "temp_k", "rho_g_m3"))
    f = gas["ghz"]
    dry, wet = gas_components_from_dry(f * 1e9, temp, p, e)
    total = gas_specific_attenuation(f * 1e9, temp, p + e, rho)
    for key, value in [("dry_db_km", dry), ("wet_db_km", wet), ("total_db_km", total)]:
        yield from _compare(source, key, f, value, gas[key])

    f = detail["ghz"]
    dry, wet = gas_components_from_dry(f * 1e9, detail["temp_k"], detail["p_hpa"], detail["e_hpa"])
    for key, value in [("dry_db_km", dry), ("wet_db_km", wet),
                       ("n_dry", dry / (0.182 * f)), ("n_wet", wet / (0.182 * f))]:
        yield from _compare(source + " detail", key, f, value, detail[key])


def _rain():
    data = _read("rain")
    f = data["ghz"] * 1e9
    el, tilt = data["elevation_deg"], data["tilt_deg"]
    kh, ah = rain_coefficients(f)
    kv, av = rain_coefficients(f, 0, 90)
    k, alpha = rain_coefficients(f, el, tilt)
    loss = rain_specific_attenuation(f, data["rate_mm_h"], el, tilt)
    for key, value in [("k_h", kh), ("alpha_h", ah), ("k_v", kv), ("alpha_v", av),
                       ("k", k), ("alpha", alpha), ("rain_db_km", loss)]:
        yield from _compare("P.838-3 Sp.Att", key, data["ghz"], value, data[key])

    # Separate diagnostic for the rounded four-column table. Never retune the fit.
    table = _read("rain_rounded")
    with (REFERENCE / "rain_rounded.csv").open(encoding="utf-8") as stream:
        printed = list(csv.DictReader(stream))
    for pol, tilt in (("h", 0), ("v", 90)):
        k, alpha = rain_coefficients(table["ghz"] * 1e9, 0, tilt)
        for key, value in [(f"k_{pol}", k), (f"alpha_{pol}", alpha)]:
            rounding = np.array([0.5 * 10**-len(row[key].split(".")[1]) for row in printed])
            yield from _compare(TABLE, key, table["ghz"], value, table[key], rounding=rounding)


def _cloud():
    sheet = "P.840-9 A_Clouds"
    data = _read("cloud")
    f = data["ghz"]
    # Compute the local coefficient from the workbook permittivity (H:J).
    reference = 0.819 * f / (data["eps_imag"] * (1 + data["eta"]**2))
    local = liquid_water_coefficient(f * 1e9, 273.75)
    yield from _compare(sheet, "local_coeff_db_km_per_g_m3", f, local, reference)
    # Eqs. (14) and (13) are verification-only. L(p) is supplied, not predicted.
    mass = local * (0.1522 * np.exp(-(f + 23.9589)**2 / 3299.1)
                    + 11.51 * np.exp(-(f - 219.2096)**2 / 2759500) - 10.4912)
    slant = mass * data["water_kg_m2"] / np.sin(np.deg2rad(data["elevation_deg"]))
    yield from _compare(sheet, "mass_coeff_db_m2_kg", f, mass, data["mass_coeff_db_m2_kg"])
    yield from _compare(sheet, "slant_db", f, slant, data["slant_db"])

    f = np.arange(1., 201.)
    for temp in (263.15, 273.75, 288.15, 303.15):
        for density in (0.05, 0.5):
            ref = _complex_debye(f, temp) * density
            prediction = fog_specific_attenuation(f * 1e9, density, temp)
            yield from _compare("P.840-9 complex Debye", f"fog_db_km_{temp}K_{density}g_m3",
                                f, prediction, ref)


def _metrics(points):
    groups = {}
    for row in points:
        groups.setdefault((row["source"], row["quantity"]), []).append(row)
    for (source, quantity), rows in groups.items():
        errors = np.array([r["abs_error"] for r in rows])
        relative = [r["relative_error"] for r in rows if r["relative_error"] != ""]
        yield dict(source=source, quantity=quantity, cases=len(rows),
                   failures=sum(r["status"] == "FAIL" for r in rows),
                   mae=errors.mean(), rmse=np.sqrt(np.mean(errors**2)), max_abs=errors.max(),
                   max_relative=max(relative, default=""))


def _write(path, rows, columns):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path):
    """Write traceable comparisons, separating formula checks from print diagnostics."""
    output.mkdir(parents=True, exist_ok=True)
    points = [*_gas(), *_rain(), *_cloud()]
    failures = [p for p in points if p["status"] == "FAIL"]
    metrics = list(_metrics(points))
    _write(output / "validation_points.csv", points, points[0].keys())
    _write(output / "validation_failures.csv", failures, points[0].keys())
    _write(output / "validation_metrics.csv", metrics, metrics[0].keys())
    summary = {"rtol": RTOL, "atol": ATOL, "workbook": "CG-3M3J-13-ValEx-Rev8.3.1",
               "table5_tolerance": "half of the last printed digit"}
    for name, table in [("formula", False), ("table5", True)]:
        count = sum((r["source"] == TABLE) == table for r in points)
        failed = sum((r["source"] == TABLE) == table for r in failures)
        summary.update({f"{name}_checks": count, f"{name}_failures": failed,
                        f"{name}_status": "FAIL" if failed else "PASS"})
    printed = [r for r in failures if r["source"] == TABLE]
    summary["table5_regression_ok"] = len(printed) == len(TABLE5_ALPHA_V) and all(
        r["quantity"] == "alpha_v" and r["ghz"] in TABLE5_ALPHA_V
        and abs(r["computed"] - r["reference"] - TABLE5_ALPHA_V[r["ghz"]]) <= 1e-12
        for r in printed
    )
    with (output / "validation_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    if summary["formula_failures"]:
        raise AssertionError(f"Formula validation failed. See {output / 'validation_failures.csv'}")
    if not summary["table5_regression_ok"]:
        raise AssertionError(f"Table 5 discrepancies changed. See {output / 'validation_failures.csv'}")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new comparison directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(run(args.out), indent=2))
