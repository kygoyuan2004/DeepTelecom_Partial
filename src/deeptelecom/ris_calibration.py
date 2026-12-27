"""Estimate a fixed panel's individual amplitude/phase offsets from complex sounding.

The probe uses two states per cell, one coherent carrier sample per control
pattern, and a separate constant column for an unknown static direct path.
"""

from __future__ import annotations

import csv
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .base import Strict
from .bundle import hash_file, read, write
from .config import SimulationConfig, validate
from .ris_optimize import carrier, program, state_values
from .scenes import canonical, digest


def panel_identity(c):
    p = c.ris
    if p is None:
        raise ValueError("expected a RIS panel")
    hardware = p.model_dump(
        include={
            "rows",
            "columns",
            "spacing_m",
            "row_spacing_m",
            "bits",
            "response_table",
            "fill_factor",
            "amplitude",
            "device_id",
        }
    )
    return digest(canonical([c.radio.frequency_hz, c.antenna.polarization, hardware]))


def _reference(c):
    validate(c)
    if c.ris is None or c.ris.amplitude == 0:
        raise ValueError("a reflecting panel is required")
    if c.ris.amplitude_scale is not None or c.ris.phase_error_rad is not None:
        raise ValueError("use a nominal panel without an existing calibration")
    return panel_identity(c)


def probe(c):
    """An order-L Sylvester code. Row k selects a state by parity of k & (cell+1)."""
    hardware = _reference(c)
    p = c.ris
    n = p.rows * p.columns
    values = state_values(c) if p.bits else np.array([1.0, -1.0])
    a, b = np.unravel_index(
        np.argmax(abs(values[:, None] - values[None, :])), (len(values), len(values))
    )
    if abs(values[a] - values[b]) < 1e-5:
        raise ValueError("insufficient phase-state contrast")
    return {
        "schema_id": "deeptelecom-ris-probe-v1",
        "panel_sha256": hardware,
        "reference_sha256": digest(canonical(c.model_dump())),
        "carrier_hz": c.radio.frequency_hz,
        "shape": [p.rows, p.columns],
        "order": 1 << n.bit_length(),
        "positive_state": int(a),
        "negative_state": int(b),
        "phase_continuous": not p.bits,
        "protocol": "row-major cell j, parity(k & (j+1)) selects positive (even) or negative (odd). Continuous commands are 0 and pi.",
        "measurement": "coherent complex channel at the selected port pair, one carrier, unit-normalized and constant reference, path and gains fixed within sweep",
    }


def pilot_states(plan, k):
    rows, cols = plan["shape"]
    if type(k) is not int or not 0 <= k < plan["order"]:
        raise ValueError("probe row out of bounds")
    j = np.arange(1, rows * cols + 1, dtype=np.uint32)
    mask = np.bitwise_count(j & k) % 2
    return np.where(mask, plan["negative_state"], plan["positive_state"]).reshape(rows, cols)


def _transform(y):
    out = np.array(y, complex, copy=True)
    w = 1
    while w < len(out):
        pairs = out.reshape(-1, 2, w)
        left = pairs[:, 0].copy()
        pairs[:, 0] += pairs[:, 1]
        pairs[:, 1] = left - pairs[:, 1]
        w *= 2
    return out


def _basis(c):
    plan = probe(c)
    d = carrier(c)
    z = d["h_br"][0] * d["h_ru"][0] * c.ris.amplitude
    values = state_values(c) if c.ris.bits else np.array([1.0, -1.0])
    a, b = values[plan["positive_state"]], values[plan["negative_state"]]
    return z, (a + b) / 2, (a - b) / 2, d["direct"][0]


class PanelCalibration(Strict, frozen=True):
    schema_id: Literal["deeptelecom-ris-calibration-v1"] = "deeptelecom-ris-calibration-v1"
    panel_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    reference_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    observation_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    source: Literal["complex_measurement", "synthetic_test"]
    amplitude_scale: list[list[float]]
    phase_error_rad: list[list[float]]
    samples: int = Field(ge=2)
    clipped_cells: int = Field(ge=0)
    residual_rms: float = Field(ge=0)

    @model_validator(mode="after")
    def check(self):
        amplitude = np.asarray(self.amplitude_scale)
        phase = np.asarray(self.phase_error_rad)
        if (
            amplitude.ndim != 2
            or not amplitude.size
            or phase.shape != amplitude.shape
            or np.any((amplitude < 0) | (amplitude > 1))
            or np.any(abs(phase) > np.pi + 1e-12)
        ):
            raise ValueError("invalid per-cell complex gains")
        return self

    def apply(self, c: SimulationConfig, *, compensate=True):
        if _reference(c) != self.panel_sha256 or np.shape(self.amplitude_scale) != (
            c.ris.rows,
            c.ris.columns,
        ):
            raise ValueError("wrong panel geometry, carrier, polarization or state response")
        q = c.model_copy(deep=True)
        q.ris.amplitude_scale = deepcopy(self.amplitude_scale)
        q.ris.phase_error_rad = deepcopy(self.phase_error_rad)
        validate(q)
        return program(q) if compensate else q


@dataclass(frozen=True)
class _Sweep:
    plan: dict
    observed_hash: str
    coefficients: np.ndarray
    basis: np.ndarray

    def score(self, gain):
        # Walsh coefficients after removing the unknown constant field.
        measured = self.coefficients[1:]
        predicted = np.zeros_like(measured)
        count = len(self.basis)
        predicted[:count] = self.basis
        scale = float(np.linalg.norm(measured))
        if not np.isfinite(scale) or scale <= 1e-18:
            raise ValueError("no detectable panel contrast in sounding")
        nominal = float(np.linalg.norm(measured - predicted))
        predicted[:count] *= gain
        corrected = float(np.linalg.norm(measured - predicted))
        return {
            "reference_sha256": self.plan["reference_sha256"],
            "observation_sha256": self.observed_hash,
            "samples": len(self.coefficients),
            "illuminated_cells": int(np.count_nonzero(self.basis)),
            "centered_rms": scale,
            "nominal_nrmse": nominal / scale,
            "corrected_nrmse": corrected / scale,
            "residual_rms": corrected,
        }


def _sweep(c, observed, hardware, seen):
    plan = probe(c)
    if hardware is not None and plan["panel_sha256"] != hardware:
        raise ValueError("all sweeps require the same panel, carrier and polarization")
    y = np.asarray(observed)
    if y.shape != (plan["order"],) or y.dtype.kind != "c" or not np.isfinite(y).all():
        raise ValueError("one finite complex carrier sample per probe row is required")
    raw = np.ascontiguousarray(y, dtype="<c16").copy()
    # Treat signed zero and a different CSV formatting as the same observation.
    raw.real[raw.real == 0] = 0
    raw.imag[raw.imag == 0] = 0
    fingerprint = digest(raw.tobytes())
    if fingerprint in seen:
        raise ValueError("duplicate observations in calibration or holdout")
    seen.add(fingerprint)
    z, _, contrast, _ = _basis(c)
    if not np.any(z):
        raise ValueError("unobservable panel in sweep")
    coeff = _transform(raw) / len(raw)
    if not np.isfinite(coeff).all():
        raise ValueError("complex channel outside numerical range")
    return _Sweep(plan, fingerprint, coeff, z * contrast)


def calibrate_panel(training, *, source, holdout=()):
    """Fit shared passive errors from (config, complex sweep) pairs.

    Each sweep may have different illumination and its own constant
    background. Channel units and phase reference must be shared across
    views. The optional holdout sweeps are only read after fitting.
    """
    if not (1 <= len(training) <= 64) or len(holdout) > 64:
        raise ValueError("expected 1–64 training and up to 64 validation sweeps")
    seen = set()
    panel = None
    sweeps = []
    for c, y in training:
        row = _sweep(c, y, panel, seen)
        panel = row.plan["panel_sha256"]
        sweeps.append(row)
    plan = sweeps[0].plan
    # With an independent intercept per sweep and orthogonal probe columns,
    # least squares reduces to a single complex division per physical cell.
    basis = np.stack([s.basis for s in sweeps])
    strength = np.linalg.norm(basis, axis=0)
    if np.min(strength) <= max(1e-18, np.max(strength) * 1e-6):
        raise ValueError("unobservable or poorly illuminated cells across training sweeps")
    coeff = np.stack([s.coefficients[1 : 1 + len(strength)] for s in sweeps])
    if len(sweeps) == 1:
        estimate = coeff[0] / basis[0]
    else:
        estimate = np.sum(basis.conj() * coeff, axis=0) / np.sum(abs(basis) ** 2, axis=0)
    if not np.isfinite(estimate).all() or np.max(abs(estimate)) < 1e-10:
        raise ValueError("no detectable panel contrast in sounding")
    amp = abs(estimate)
    phase = np.angle(estimate)
    clipped = np.minimum(amp, 1)
    gain = clipped * np.exp(1j * phase)
    scores = [row.score(gain) for row in sweeps]

    def fingerprint(key):
        hashes = [score[key] for score in scores]
        return hashes[0] if len(hashes) == 1 else digest(canonical(hashes))

    profile = PanelCalibration(
        panel_sha256=panel,
        reference_sha256=fingerprint("reference_sha256"),
        observation_sha256=fingerprint("observation_sha256"),
        source=source,
        amplitude_scale=clipped.reshape(plan["shape"]).tolist(),
        phase_error_rad=phase.reshape(plan["shape"]).tolist(),
        samples=sum(s["samples"] for s in scores),
        clipped_cells=int(np.sum(amp > 1 + 1e-12)),
        residual_rms=float(np.sqrt(np.mean([s["residual_rms"] ** 2 for s in scores]))),
    )
    validation = [_sweep(c, y, panel, seen).score(gain) for c, y in holdout]
    return profile, {
        "training": scores,
        "holdout": validation,
        "weakest_relative_illumination": float(np.min(strength) / np.max(strength)),
        "physical_validation": "unvalidated",
    }


def fit_panel(c: SimulationConfig, observed, *, source):
    return calibrate_panel([(c, observed)], source=source)[0]


def read_observations(path, c):
    plan = probe(c)
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["k", "real", "imag"]:
            raise ValueError("expected header k,real,imag")
        for row in reader:
            if len(row) != 3 or int(row[0]) != len(rows) or len(rows) >= plan["order"]:
                raise ValueError("expected complete ordered rows starting at k=0")
            rows.append(complex(float(row[1]), float(row[2])))
    if len(rows) != plan["order"]:
        raise ValueError("incomplete sweep")
    return np.array(rows)


def export_probe(c, out):
    plan = probe(c)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", plan)
    with (out / "patterns.bin").open("wb") as f:
        for k in range(plan["order"]):
            grid = pilot_states(plan, k)
            f.write(
                np.packbits(grid.ravel() == plan["negative_state"], bitorder="little").tobytes()
            )
    with (out / "observations.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "real", "imag"])
        writer.writerows([i, "", ""] for i in range(plan["order"]))
    return dict(
        order=plan["order"],
        pattern_sha256=hash_file(out / "patterns.bin"),
        reference_sha256=plan["reference_sha256"],
    )


def read_panel(path):
    return PanelCalibration.model_validate(read(Path(path)))
