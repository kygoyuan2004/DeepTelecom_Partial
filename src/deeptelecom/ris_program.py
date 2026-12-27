"""Check the commands an operator would send against the verified result."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from .bundle import hash_file, load, read
from .config import load_config, validate
from .ris import RISBackend
from .ris_band import band_power, band_program
from .ris_calibration import read_panel
from .ris_optimize import program

OBJECTIVE = "carrier power at one reference port pair"
BAND_OBJECTIVE = "mean link power across antenna ports and occupied frequencies"


def command_bytes(run):
    p = run.config.ris
    state = run.data["state_index"]
    volts = run.data.get("command_voltage_v")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["row", "column", "command_rad", "state", "voltage_v"])
    for i, j in np.ndindex(p.rows, p.columns):
        writer.writerow(
            [
                i,
                j,
                float(run.data["command_rad"][i, j]),
                int(state[i, j]) if p.bits else "",
                float(volts[i, j]) if volts is not None else "",
            ]
        )
    return buf.getvalue().encode("utf8")


def _power(config):
    return RISBackend().solve(config)["coverage_dbm"][1, 10]


def _agree(db, recorded):
    if np.isneginf(db):
        return recorded is None
    return type(recorded) in (int, float) and np.isfinite(db) and abs(float(db) - recorded) < 1e-7


def verify_program(path):
    """Verify an optimize result without requiring access to the original input paths."""
    root = Path(path)
    files = ("commands.csv", "comparison.json", "optimized.json", "result", "profile.json")
    if any((root / name).is_symlink() for name in files):
        raise ValueError("symlink in program")
    run = load(root / "result")
    document = read(root / "comparison.json")
    if run.config.ris is None or not isinstance(document, dict):
        raise ValueError("expected a RIS program")
    m = run.manifest
    filename = m["original_input"]["filename"] if "original_input" in m else m["input_file"]
    source = root / "result" / filename
    p = root / "profile.json"
    q = root / "optimized.json"
    if (
        document["config_sha256"] != hash_file(source)
        or document["optimized_sha256"] != hash_file(q)
        or document["result_sha256"] != hash_file(root / "result" / "run_manifest.json")
        or read(q) != run.config.model_dump()
    ):
        raise ValueError("program configuration mismatch")
    if document["profile_sha256"] != (hash_file(p) if p.exists() else None):
        raise ValueError("program profile mismatch")
    if document["commands_sha256"] != hash_file(root / "commands.csv") or (
        root / "commands.csv"
    ).read_bytes() != command_bytes(run):
        raise ValueError("program command file mismatch")
    if (
        document["objective"] not in (OBJECTIVE, BAND_OBJECTIVE)
        or document["reference"] != run.data["reference"].tolist()
    ):
        raise ValueError("program objective or port mismatch")
    c = load_config(source)
    validate(c)
    base = read_panel(p).apply(c, compensate=False) if p.exists() else c
    use_band = document["objective"] == BAND_OBJECTIVE
    optimal = band_program(base) if use_band else program(base)
    if use_band:
        value = document["optimized_band_dbm"]
        if not (
            _agree(band_power(run.config, run.data), value)
            and _agree(band_power(optimal, RISBackend().solve(optimal)), value)
            and _agree(band_power(base, RISBackend().solve(base)), document["before_band_dbm"])
        ):
            raise ValueError("band power mismatch")
    # Equivalent carrier-optimal commands can differ across floating point
    # implementations. Compare the complete setup and the objective value.
    omit = {"ris": {"phase_rad", "state_index"}}
    if optimal.model_dump(exclude=omit) != run.config.model_dump(exclude=omit):
        raise ValueError("program configuration changed outside the controls")
    db = document["optimized_carrier_dbm"]
    if (
        not _agree(run.data["coverage_dbm"][1, 10], db)
        or not _agree(_power(optimal), db)
        or not _agree(_power(base), document["before_carrier_dbm"])
    ):
        raise ValueError("program power mismatch")
    return dict(
        integrity="PASS",
        internal_consistency="PASS",
        physical_validation="unvalidated",
        cells=c.ris.rows * c.ris.columns,
        **(dict(optimized_band_dbm=document["optimized_band_dbm"]) if use_band else {}),
        optimized_carrier_dbm=db,
        commands_sha256=document["commands_sha256"],
        profile_sha256=document["profile_sha256"],
    )
