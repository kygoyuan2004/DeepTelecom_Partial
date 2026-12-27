"""Empirical wideband calibration for a fixed link and a binary panel.

Fit the response to actual switch patterns. The coefficients include both
propagation legs and instrument gains. They cannot be applied as hardware
offsets to a different geometry or used as de-embedded reflection factors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .ris_optimize import optimal_states
from .scenes import digest

_AXES = ("link_id", "center_hz", "tone_id", "states")
_STATS = ("weights", "mean_csi", "condition", "observations_sha256")
_LIMIT = 8_388_608


def _read(path, fields):
    try:
        with ZipFile(path) as z:
            entries = z.infolist()
            if sorted(f.filename for f in entries) != sorted(k + ".npy" for k in fields):
                raise ValueError(f"expected exactly {fields}")
            if sum(f.file_size for f in entries) > 160 * 1024**2:
                raise ValueError("CSI archive exceeds input budget")
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in fields}
    except (BadZipFile, EOFError) as exc:
        raise ValueError("invalid CSI archive") from exc
    return {k: a.item() if a.ndim == 0 else a for k, a in data.items()}


def _array(a, kind, dtype):
    x = np.asarray(a)
    if x.dtype.kind not in kind or not np.isfinite(x).all():
        raise ValueError(f"expected finite {dtype} array")
    result = x.astype(dtype, copy=True, order="C")
    if not np.isfinite(result).all():
        raise ValueError("outside supported range")
    result.setflags(write=False)
    return result


def _codes(states):
    return {row.tobytes() for row in np.packbits(states.reshape(len(states), -1), axis=1)}


def _signature(y):
    values = y.astype("<c16", copy=True)
    values.real[values.real == 0] = 0
    values.imag[values.imag == 0] = 0
    return digest(values.tobytes())


def _design(states):
    v = states.reshape(len(states), -1).astype(float)
    v *= 2
    v -= 1
    return np.column_stack((np.ones(len(v)), v))


@dataclass(frozen=True, eq=False)
class CSISweep:
    """One row per distinct binary command. Average repeats coherently before import.

    link_id identifies a fixed setup including panel wiring, positions,
    bandwidth, RF chain, gain and clock. tone_id preserves acquisition order.
    A candidate book has no csi. A measured sweep has complex [command,tone] CSI.
    """

    link_id: str
    center_hz: float
    tone_id: np.ndarray
    states: np.ndarray
    csi: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.link_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", self.link_id
        ):
            raise ValueError("expected a stable link ID")
        if (
            isinstance(self.center_hz, bool)
            or not isinstance(self.center_hz, (float, int, np.integer, np.floating))
            or not 0 < self.center_hz <= 1e13
        ):
            raise ValueError("invalid center frequency in Hz")
        tone = np.asarray(self.tone_id)
        if (
            tone.ndim != 1
            or tone.dtype.kind not in "iu"
            or not 1 <= tone.size <= 4096
            or np.any(tone > 2**31 - 1)
            or np.any(tone < -(2**31))
            or len(np.unique(tone)) != len(tone)
        ):
            raise ValueError("provide distinct integer tone IDs in acquisition order")
        x = np.asarray(self.states)
        if (
            x.ndim != 3
            or x.dtype.kind not in "biu"
            or not 1 <= len(x) <= 16384
            or not 1 <= x.shape[1] * x.shape[2] <= 1024
            or x.size > _LIMIT
            or len(x) * len(tone) > _LIMIT
            or np.any((x != 0) & (x != 1))
        ):
            raise ValueError("expected binary states [commands, rows, columns] within budget")
        if len(_codes(x)) != len(x):
            raise ValueError("repeated commands, aggregate their frames before fitting")
        object.__setattr__(self, "states", _array(x, "biu", np.uint8))
        object.__setattr__(self, "tone_id", _array(tone, "iu", np.int32))
        object.__setattr__(self, "center_hz", float(self.center_hz))
        if self.csi is not None:
            if np.shape(self.csi) != (len(x), len(tone)):
                raise ValueError("expected complex CSI [commands, tones]")
            object.__setattr__(self, "csi", _array(self.csi, "c", np.complex128))

    @classmethod
    def load(cls, path, *, measured=True):
        return cls(**_read(path, (*_AXES, "csi") if measured else _AXES))

    def axes(self):
        return {key: getattr(self, key) for key in _AXES}

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez(f, **self.axes(), **({} if self.csi is None else {"csi": self.csi}))


def csi_metrics(actual, predicted):
    """Error in complex amplitude and dB error of the mean linear power across tones."""
    actual, predicted = (np.asarray(a) for a in (actual, predicted))
    if (
        actual.ndim != 2
        or not actual.size
        or actual.shape != predicted.shape
        or any(a.dtype.kind != "c" or not np.isfinite(a).all() for a in (actual, predicted))
    ):
        raise ValueError("finite matching complex matrices required")
    scale = max(float(np.max(abs(actual))), float(np.max(abs(predicted))))
    if not 0 < scale < np.inf:
        raise ValueError("no usable CSI power")
    a, b = actual.astype(complex) / scale, predicted.astype(complex) / scale
    power = np.mean(abs(a) ** 2, axis=1)
    estimated = np.mean(abs(b) ** 2, axis=1)
    if not power.max() > 0:
        raise ValueError("no observed CSI power")
    nrmse = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    if not np.isfinite(nrmse):
        raise ValueError("CSI error outside numerical range")
    nz = (power > 0) & (estimated > 0)
    delta = 10 * (np.log10(estimated[nz]) - np.log10(power[nz]))
    return dict(
        complex_nrmse=nrmse,
        valid_power_rows=int(nz.sum()),
        band_power_mae_db=float(np.mean(abs(delta))) if len(delta) else None,
        band_power_rmse_db=float(np.sqrt(np.mean(delta**2))) if len(delta) else None,
    )


@dataclass(frozen=True, eq=False)
class CSIProfile:
    """Fixed-link coefficients. Row zero is a background, not a measured LOS path."""

    training: CSISweep
    weights: np.ndarray
    mean_csi: np.ndarray
    condition: float
    observations_sha256: str

    def __post_init__(self):
        tr = self.training
        p = tr.states[0].size + 1
        if tr.csi is not None or len(tr.states) < p:
            raise ValueError("invalid CSI profile axes")
        if (
            np.shape(self.weights) != (p, len(tr.tone_id))
            or np.shape(self.mean_csi) != (len(tr.tone_id),)
            or type(self.condition) not in (int, float)
            or not 1 <= self.condition <= 1e6
            or not isinstance(self.observations_sha256, str)
            or not re.fullmatch("[a-f0-9]{64}", self.observations_sha256)
        ):
            raise ValueError("invalid CSI profile")
        for key in ("weights", "mean_csi"):
            object.__setattr__(self, key, _array(getattr(self, key), "c", np.complex128))

    @classmethod
    def load(cls, path):
        data = _read(path, (*_AXES, *_STATS))
        book = CSISweep(**{k: data.pop(k) for k in _AXES})
        return cls(book, **data)

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez(f, **self.training.axes(), **{k: getattr(self, k) for k in _STATS})

    def predict(self, book: CSISweep):
        tr = self.training
        if (
            book.link_id != tr.link_id
            or book.center_hz != tr.center_hz
            or not np.array_equal(tr.tone_id, book.tone_id)
            or tr.states.shape[1:] != book.states.shape[1:]
        ):
            raise ValueError("link, carrier, tone order or panel mismatch")
        y = _design(book.states) @ self.weights
        if not np.isfinite(y).all():
            raise ValueError("nonfinite CSI prediction")
        return y

    def optimize(self, tone_id):
        """Single-tone optimum in this affine model. No transmitted control is implied."""
        where = np.flatnonzero(self.training.tone_id == tone_id)
        if (
            isinstance(tone_id, bool)
            or not isinstance(tone_id, (int, np.integer))
            or len(where) != 1
        ):
            raise ValueError("unknown tone ID")
        z = self.weights[:, where[0]]
        bits = optimal_states(z[0], z[1:], np.array([-1.0, 1.0]))
        return bits.astype(np.uint8).reshape(self.training.states.shape[1:])

    def evaluate(self, holdout: CSISweep):
        if holdout.csi is None:
            raise ValueError("measurements required for held-out scoring")
        pred = self.predict(holdout)
        repeated = _codes(self.training.states) & _codes(holdout.states)
        if repeated or self.observations_sha256 == _signature(holdout.csi):
            raise ValueError("training commands or observations reused")
        y = holdout.csi
        return dict(
            commands=len(y),
            physical_validation="unvalidated",
            model=csi_metrics(y, pred),
            training_mean=csi_metrics(y, np.broadcast_to(self.mean_csi, y.shape)),
            shifted_commands=csi_metrics(y, np.roll(pred, 1, axis=0)) if len(y) > 1 else None,
        )


def fit_csi(sweep: CSISweep) -> CSIProfile:
    """Solve a complex least-squares problem per tone using one common binary design."""
    if sweep.csi is None:
        raise ValueError("training observations required")
    if len(sweep.states) < sweep.states[0].size + 1:
        raise ValueError("too few commands for background and all elements")
    x = _design(sweep.states)
    y = sweep.csi
    if not np.any(y != y[:1]):
        raise ValueError("no measured command contrast")
    try:
        weights, _, rank, sv = np.linalg.lstsq(x, y, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("unstable CSI design") from exc
    if rank != x.shape[1] or sv[0] > 1e6 * sv[-1]:
        raise ValueError("rank deficient or ill-conditioned binary design")
    return CSIProfile(
        CSISweep(**sweep.axes()), weights, y.mean(0), float(sv[0] / sv[-1]), _signature(y)
    )
