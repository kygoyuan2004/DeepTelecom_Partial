"""Experimental local interfaces. None confer calibration or external validation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Protocol

import numpy as np
from pydantic import Field, model_validator
from scipy.io import loadmat
from scipy.signal import convolve

from .base import Strict
from .config import RadioConfig

Id = Annotated[str, Field(min_length=1, max_length=128)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Waveform(Strict, frozen=True):
    template_version: Id
    parameters_json: str = "{}"
    frequency_hz: float = Field(gt=0)
    sample_rate_hz: float = Field(gt=0)
    start_s: float = 0.0
    tx_ports: tuple[Id, ...] = Field(min_length=1)
    seed: int = Field(ge=0)
    scaling: Literal["unit_total", "absolute_w"]


def load_waveform(path: Path | str) -> tuple[Waveform, np.ndarray]:
    """Import an offline MATLAB v5/v7 or NPZ exchange file, paired with its JSON metadata."""
    path = Path(path)
    info = Waveform.model_validate_json(path.with_suffix(".json").read_bytes())
    if path.suffix == ".mat":
        x = loadmat(path, variable_names=["tx_iq"])["tx_iq"]
        if x.ndim == 2 and x.shape[1] == 1 and len(info.tx_ports) == 1:
            x = x.T
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            x = f["tx_iq"]
    else:
        raise ValueError("expected a local MAT or NPZ file")
    if (
        x.ndim != 2
        or x.shape[0] != len(info.tx_ports)
        or x.dtype.kind != "c"
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected complex tx_iq[tx_port,sample]")
    return info, x.astype(np.complex64)


def receive(
    tx: np.ndarray,
    info: Waveform,
    radio: RadioConfig,
    channel: dict[str, np.ndarray],
    *,
    rx: int = 0,
    source: int = 0,
    noise_w: float = 0.0,
    noise_seed: int = 0,
    half_width: int = 12,
) -> dict[str, np.ndarray]:
    """One static MIMO link. Consume weather-adjusted CIR once. Output includes the full tail."""
    if (radio.frequency_hz, radio.sample_rate_hz) != (info.frequency_hz, info.sample_rate_hz):
        raise ValueError("waveform carrier or sample rate mismatch")
    if "frequency_hz" in channel and float(channel["frequency_hz"]) != radio.frequency_hz:
        raise ValueError("channel carrier mismatch")
    if (
        not np.isfinite(noise_w)
        or noise_w < 0
        or min(rx, source, noise_seed) < 0
        or type(half_width) is not int
        or not 1 <= half_width <= 128
    ):
        raise ValueError("invalid noise, filter or link index")
    mask = channel["valid"][rx, source]
    cir = channel["cir"][rx, :, source, :, :]
    tau = channel["tau_s"][rx, source]
    if (
        mask.dtype.kind != "b"
        or mask.ndim != 1
        or cir.shape[-1:] != mask.shape
        or tau.shape != mask.shape
        or not np.isfinite(cir[..., mask]).all()
        or not np.isfinite(tau[mask]).all()
        or np.any(tau[mask] < 0)
    ):
        raise ValueError("invalid static link")
    x = np.asarray(tx, dtype=np.complex128)
    nr, nt, _ = cir.shape
    if (
        x.ndim != 2
        or x.shape[0] != nt
        or not x.shape[1]
        or not np.isfinite(x).all()
        or len(set(info.tx_ports)) != nt
        or len(info.tx_ports) != nt
    ):
        raise ValueError("invalid waveform or port count")
    power = np.mean(np.sum(np.abs(x) ** 2, axis=0))
    watts = 10 ** ((radio.power_dbm - 30) / 10)
    expected = 1.0 if info.scaling == "unit_total" else watts
    if not np.isclose(power, expected, atol=0, rtol=1e-5):
        raise ValueError("waveform total power differs from scaling declaration")
    if info.scaling == "unit_total":
        x = x * np.sqrt(watts)
    delays = tau[mask].astype(np.float64) * radio.sample_rate_hz
    if delays.max(initial=0) > 1e6:
        raise ValueError("delay exceeds local waveform budget")
    fractional = not np.array_equal(delays, np.rint(delays))
    pad = half_width if fractional else 0
    size = int(np.floor(delays.max(initial=0))) + 1 + 2 * pad
    n = x.shape[1] + size - 1
    if nr * nt * size + nr * n > 8_000_000:
        raise ValueError("waveform exceeds local memory budget")
    taps = np.zeros((nr, nt, size), complex)
    for p, delay in zip(np.flatnonzero(mask), delays, strict=True):
        i = int(delay)
        if delay == i:
            taps[:, :, i + pad] += cir[:, :, p]
        else:
            window = np.sinc(np.arange(-pad, pad + 1) - (delay - i)) * np.kaiser(2 * pad + 1, 8.6)
            taps[:, :, i : i + len(window)] += cir[:, :, p, None] * (window / window.sum())
    clean = np.zeros((nr, n), complex)
    for r in range(nr):
        for t in range(nt):
            clean[r] += convolve(x[t], taps[r, t], mode="full")
    rng = np.random.default_rng(noise_seed)
    noise = np.sqrt(noise_w / 2) * (
        rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
    )
    return {
        "time_s": info.start_s + (np.arange(n) - pad) / info.sample_rate_hz,
        "tap_delay_s": (np.arange(size) - pad) / info.sample_rate_hz,
        "taps": taps,
        "clean": clean.astype(np.complex64),
        "noisy": (clean + noise).astype(np.complex64),
        "noise_w": np.array(noise_w),
        "noise_seed": np.array(noise_seed),
        "padding": np.array(pad),
    }


class Measurement(Strict, frozen=True):
    record_id: Id
    source: Literal["measurement", "synthetic_test"]
    site_id: Id
    region_id: Id
    time_utc_ns: int = Field(ge=0)
    device_id: Id
    calibration_id: Id
    evidence_sha256: Digest
    position_m: tuple[float, float, float]
    split: Literal["calibration", "validation", "held_out"]
    observed_loss_db: float
    simulated_loss_db: float
    uncertainty_db: float = Field(ge=0)
    quality: Literal["ok", "saturated", "below_floor", "missing"]


def import_measurements(path: Path | str) -> tuple[Measurement, ...]:
    """Read local JSON Lines. The file refers to raw instrument records by digest."""
    with Path(path).open("rb") as f:
        rows = tuple(Measurement.model_validate_json(line) for line in f)
    if (
        not rows
        or len({r.record_id for r in rows}) != len(rows)
        or len({r.source for r in rows}) != 1
    ):
        raise ValueError("missing records, mixed sources or duplicate ID")
    for key in ("site_id", "region_id", "position_m", "evidence_sha256"):
        split = {}
        for row in rows:
            if split.setdefault(getattr(row, key), row.split) != row.split:
                raise ValueError(f"{key} crosses splits")
    return rows


class PropagationFit(Protocol):
    """Candidate version of material or propagation parameters fitted on calibration rows only."""

    def fit(self, calibration: Sequence[Measurement]) -> dict[str, float]: ...


def fit_bias(rows: Sequence[Measurement]) -> float:
    """Single additive power-loss bias for MAE. No validation or held-out updates."""
    residual = [
        r.observed_loss_db - r.simulated_loss_db
        for r in rows
        if r.split == "calibration" and r.quality == "ok"
    ]
    if not residual:
        raise ValueError("no usable calibration records")
    return float(np.median(residual))


class Reconstruction(Strict, frozen=True):
    world_id: Id
    source_assets: tuple[tuple[Literal["image", "video", "gis"], Digest], ...] = Field(min_length=1)
    visual_3dgs_sha256: Digest | None = None
    rf_mesh_sha256: Digest
    topology_report_sha256: Digest
    transform_sha256: Digest
    material_probabilities: dict[Id, Annotated[float, Field(ge=0, le=1)]]
    permittivity_std: float = Field(ge=0)
    validation_report_sha256: Digest | None = None

    @model_validator(mode="after")
    def normalized(self):
        if not np.isclose(sum(self.material_probabilities.values()), 1, atol=1e-8, rtol=0):
            raise ValueError("material probabilities must sum to one")
        return self


class Frame(Strict, frozen=True):
    world_id: Id
    entity_id: Id
    link_id: Id
    modality: Literal["channel", "waveform", "iq", "spectrum", "image", "semantic"]
    source: Literal["measurement", "simulation", "interpolation", "prediction"]
    start_ns: int
    end_ns: int
    available_ns: int
    sha256: Digest

    @model_validator(mode="after")
    def chronological(self):
        if not self.start_ns <= self.end_ns <= self.available_ns:
            raise ValueError("observation must be available after the final sample")
        return self


class SemanticEncoder(Protocol):
    def encode(self, visible: tuple[Frame, ...]) -> np.ndarray: ...


def encode_visible(
    model: SemanticEncoder, frames: Sequence[Frame], world_id: str, at_ns: int
) -> np.ndarray:
    """Pass only references available to the current decision, with no future predictions."""
    return model.encode(
        tuple(
            f
            for f in frames
            if f.world_id == world_id
            and f.available_ns <= at_ns
            and f.source in {"measurement", "simulation"}
        )
    )


class Prediction(Strict, frozen=True):
    action_id: Id
    predicted_power_dbm: float
    model_id: Id


class World(Strict, frozen=True):
    world_id: Id
    parameter_version: Id
    decision_ns: int
    remaining_budget: int = Field(ge=0)
    parent_id: Id | None = None
    predictions: tuple[Prediction, ...] = ()
    executed_action: Id | None = None
    observation: Frame | None = None
    rollback_to: Id | None = None

    def advance(
        self,
        new_id: str,
        candidates: tuple[Prediction, ...],
        selected: str,
        observed: Frame,
        *,
        parameter_version: str | None = None,
    ) -> World:
        keys = {c.action_id for c in candidates}
        if (
            self.remaining_budget == 0
            or selected not in keys
            or len(keys) != len(candidates)
            or observed.world_id != self.world_id
            or observed.source not in {"measurement", "simulation"}
            or observed.start_ns < self.decision_ns
            or new_id == self.world_id
        ):
            raise ValueError("invalid execution, observation or budget")
        return World(
            world_id=new_id,
            parent_id=self.world_id,
            decision_ns=observed.available_ns,
            remaining_budget=self.remaining_budget - 1,
            parameter_version=parameter_version or self.parameter_version,
            predictions=candidates,
            executed_action=selected,
            observation=observed,
        )

    def rollback(self, new_id: str, parent: World) -> World:
        """Restore the previous parameters without erasing observations or refunding probes."""
        if parent.world_id != self.parent_id or new_id in (self.world_id, parent.world_id):
            raise ValueError("expected immediate parent and a new ID")
        return World(
            world_id=new_id,
            parent_id=self.world_id,
            decision_ns=self.decision_ns,
            remaining_budget=self.remaining_budget,
            parameter_version=parent.parameter_version,
            rollback_to=parent.world_id,
        )
