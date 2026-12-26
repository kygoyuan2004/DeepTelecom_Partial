"""Extract validation fixtures without evaluating or editing the ITU workbook."""
from __future__ import annotations

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen

import openpyxl
import pymupdf

XLSX = (
    "https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/Validation%20Example/"
    "CG-3M3J-13-ValEx-Rev8.3.1.xlsx",
    "b6d3bec60105b32fa5100682cc90717724794413dedd1d00d81cfc5084904e0c",
)
PDF = (
    "https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.838-3-200503-I!!PDF-E.pdf",
    "3ab7482993e51fc63c5127a72e9e8930614e73652ac614882760817e7c1469cb",
)


def source(path, spec):
    url, digest = spec
    if path is None:
        with urlopen(url, timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected file digest for {url}. Check source revision.")
    return data


def extract(workbook, table_pdf, output):
    files = {}

    def write(name, columns, rows, count, origin):
        rows = list(rows)
        if len(rows) != count or any(len(r) != len(columns.split()) or None in r for r in rows):
            raise ValueError(f"Invalid cells or unexpected shape: {name}")
        path = output / name
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(rows)
        files[name] = dict(source=origin, rows=count,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    output.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(BytesIO(workbook), read_only=True, data_only=True)
    try:
        sheet = wb["P.676-13 SpAtt"]
        top = list(sheet.iter_rows(min_row=19, max_row=28, max_col=18, values_only=True))
        points = []
        for i in range(4, 9):
            if any(top[j][i] != top[j][i + 9] for j in range(5)):
                raise ValueError("Gas partial pressures or temperatures differ between blocks")
            freq = float(top[0][i].split()[0])
            points.append([freq, *(top[j][i] for j in range(1, 10)),
                           *(top[j][i + 9] for j in (5, 6, 8, 9))])
        write("gas_detail.csv",
              "ghz p_hpa e_hpa temp_k rho_g_m3 s1_dry f1_dry d n_dry dry_db_km "
              "s1_wet f1_wet n_wet wet_db_km", points, 5, "P.676-13 SpAtt!E19:I28,N19:R28")
        write("gas.csv", "ghz dry_db_km wet_db_km total_db_km",
              sheet.iter_rows(min_row=34, max_row=383, min_col=3, max_col=6, values_only=True),
              350, "P.676-13 SpAtt!C34:F383")
        write("rain.csv", "elevation_deg ghz rate_mm_h tilt_deg k_h k_v alpha_h alpha_v k alpha rain_db_km",
              wb["P.838-3 Sp.Att"].iter_rows(min_row=20, max_row=83, min_col=6, max_col=16,
                                             values_only=True), 64, "P.838-3 Sp.Att!F20:P83")
        cloud = wb["P.840-9 A_Clouds"].iter_rows(min_row=21, max_row=52, min_col=3, max_col=26,
                                                values_only=True)
        left = []
        for row in cloud:
            if row[:5] != row[12:17] or row[8] != row[17]:
                raise ValueError("Mismatched cloud inputs or mass coefficients")
            left.append(row[:11])
        write("cloud.csv", "lat_deg lon_deg p_percent ghz elevation_deg eps_real eps_imag eta "
              "mass_coeff_db_m2_kg water_kg_m2 slant_db", left, 32, "P.840-9 A_Clouds!C21:M52")
    finally:
        wb.close()

    # Keep trailing zeros to preserve the published precision of each value.
    coefficients = []
    with pymupdf.open(stream=table_pdf, filetype="pdf") as pdf:
        for page in list(pdf)[4:8]:
            for line in page.get_text(sort=True).splitlines():
                line = re.sub(r"^\s*1\s+000\s+", "1000 ", line)
                if re.fullmatch(r"\s*\d+(?:\.5)?(?:\s+\d+\.\d+){4}\s*", line):
                    coefficients.append(line.split())
    write("rain_rounded.csv", "ghz k_h alpha_h k_v alpha_v", coefficients, 116,
          "ITU-R P.838-3 Table 5 pp. 5-8")
    record = {"workbook": dict(url=XLSX[0], sha256=XLSX[1]),
              "table": dict(url=PDF[0], sha256=PDF[1]), "files": files}
    with (output / "sources.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, help="Local workbook (default: ITU download)")
    parser.add_argument("--pdf", type=Path, help="Local P.838-3 (default: ITU download)")
    parser.add_argument("--output", type=Path, required=True, help="Empty directory")
    args = parser.parse_args()
    extract(source(args.xlsx, XLSX), source(args.pdf, PDF), args.output)
