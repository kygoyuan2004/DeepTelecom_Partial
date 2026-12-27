"""Canonical complex-baseband waveform helpers.

The communication branch keeps a waveform independent from the legacy UAV
micro-Doppler echo branch. A :class:`Waveform` stores samples as ``[N, C]``
complex64, where ``C`` is the number of streams.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _coerce_complex(samples: Any) -> np.ndarray:
    """Normalize common IQ layouts to complex64 ``[N, C]``."""
    arr = np.asarray(samples)
    if arr.dtype == object:
        arr = np.asarray(arr.squeeze())
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim == 2 and not np.iscomplexobj(arr) and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr[0].astype(np.float32) + 1j * arr[1].astype(np.float32)
    elif arr.ndim == 2 and np.iscomplexobj(arr) and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    elif arr.ndim == 2 and not np.iscomplexobj(arr) and arr.shape[1] == 2 and arr.shape[0] != 2:
        arr = arr[:, 0].astype(np.float32) + 1j * arr[:, 1].astype(np.float32)
    elif arr.ndim > 2:
        raise ValueError(f"waveform samples must be [N] or [N,C], got {arr.shape}")
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"waveform samples must have shape [N,C] with N,C>0, got {arr.shape}")
    return np.ascontiguousarray(arr.astype(np.complex64, copy=False))


@dataclass
class Waveform:
    """A complex-baseband waveform with acquisition metadata."""

    samples: np.ndarray
    sample_rate_hz: float
    center_frequency_hz: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tx_id: str | None = None

    def __post_init__(self) -> None:
        self.samples = _coerce_complex(self.samples)
        self.sample_rate_hz = float(self.sample_rate_hz)
        if not np.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        if self.center_frequency_hz is not None:
            self.center_frequency_hz = float(self.center_frequency_hz)
        self.metadata = dict(self.metadata or {})

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def num_streams(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_s(self) -> float:
        return self.num_samples / self.sample_rate_hz

    def as_1d(self) -> np.ndarray:
        if self.num_streams != 1:
            raise ValueError(f"waveform has {self.num_streams} streams, expected one")
        return self.samples[:, 0]


def _value_from_mapping(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def load_waveform(path: str | Path, *, tx_id: str | None = None, sample_rate_hz: float | None = None,
                  center_frequency_hz: float | None = None, technology: str | None = None,
                  metadata: Mapping[str, Any] | None = None) -> Waveform:
    """Load ``.npz``, ``.npy`` or MATLAB ``.mat`` waveform files.

    MATLAB/RFGPT files conventionally contain ``y`` and ``Fs``. NumPy files
    may use ``samples`` (preferred), ``iq`` or ``y``. A real ``[2,N]`` array is
    interpreted as I/Q for compatibility with RFGPT raw IQ exports.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    payload: dict[str, Any] = {}
    if suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            keys = set(data.files)
            sample_key = next((k for k in ("samples", "waveform", "iq", "y", "signal") if k in keys), None)
            if sample_key is None:
                raise ValueError(f"{source} contains no samples/iq/y/signal array")
            samples = data[sample_key]
            for key in ("sample_rate_hz", "sample_rate", "Fs", "center_frequency_hz", "center_frequency"):
                if key in keys:
                    payload[key] = data[key].item() if np.asarray(data[key]).ndim == 0 else data[key]
            if "metadata_json" in keys:
                raw = data["metadata_json"]
                raw = raw.item() if np.asarray(raw).ndim == 0 else raw
                try:
                    payload["metadata"] = json.loads(str(raw))
                except (TypeError, json.JSONDecodeError):
                    payload["metadata"] = {"metadata_json": str(raw)}
    elif suffix == ".npy":
        samples = np.load(source, allow_pickle=False)
    elif suffix == ".mat":
        try:
            from scipy.io import loadmat  # type: ignore
        except ImportError as exc:
            raise ImportError("loading MATLAB waveforms requires scipy") from exc
        raw = loadmat(source, squeeze_me=True, struct_as_record=False)
        sample_key = next((k for k in ("samples", "iq", "y", "signal", "y_clean") if k in raw), None)
        if sample_key is None:
            raise ValueError(f"{source} contains no samples/iq/y/signal/y_clean variable")
        samples = raw[sample_key]
        payload.update({k: raw[k] for k in ("Fs", "sample_rate", "sample_rate_hz", "center_frequency_hz") if k in raw})
    elif suffix == ".csv":
        rows = []
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                try:
                    rows.append([float(value) for value in row])
                except ValueError:
                    continue
        if not rows:
            raise ValueError(f"{source} contains no numeric CSV rows")
        table = np.asarray(rows, dtype=np.float64)
        samples = table[:, 0] if table.shape[1] == 1 else table[:, 0] + 1j * table[:, 1]
    elif suffix in {".bin", ".iq"}:
        raw_iq = np.fromfile(source, dtype="<i2")
        if raw_iq.size == 0 or raw_iq.size % 2:
            raise ValueError("int16 IQ BIN must contain an even number of scalar values")
        samples = raw_iq[0::2].astype(np.float32) + 1j * raw_iq[1::2].astype(np.float32)
    else:
        raise ValueError(f"unsupported waveform format {suffix!r}; use .npz, .npy, .mat, .csv or int16 IQ BIN")
    fs = sample_rate_hz if sample_rate_hz is not None else _value_from_mapping(payload, "sample_rate_hz", "sample_rate", "Fs")
    if fs is None:
        raise ValueError(f"{source} has no sample rate; pass sample_rate_hz explicitly")
    fc = center_frequency_hz if center_frequency_hz is not None else _value_from_mapping(payload, "center_frequency_hz", "center_frequency")
    file_metadata = payload.get("metadata", {})
    if not isinstance(file_metadata, Mapping):
        file_metadata = {"source_metadata": str(file_metadata)}
    merged_metadata = dict(file_metadata)
    merged_metadata.setdefault("source_path", str(source))
    if technology is not None:
        merged_metadata.setdefault("technology", technology)
    merged_metadata.update(dict(metadata or {}))
    return Waveform(samples=samples, sample_rate_hz=float(np.asarray(fs).squeeze()),
                    center_frequency_hz=None if fc is None else float(np.asarray(fc).squeeze()), metadata=merged_metadata, tx_id=tx_id)


def write_waveform_npz(path: str | Path, waveform: Waveform | np.ndarray, *, sample_rate_hz: float | None = None,
                       center_frequency_hz: float | None = None, metadata: Mapping[str, Any] | None = None) -> Path:
    """Write a waveform in the canonical NumPy interchange format."""
    if isinstance(waveform, Waveform):
        obj = waveform
    else:
        if sample_rate_hz is None:
            raise ValueError("sample_rate_hz is required when writing a raw array")
        obj = Waveform(waveform, sample_rate_hz, center_frequency_hz, dict(metadata or {}))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(obj.metadata)
    meta.setdefault("num_samples", obj.num_samples)
    meta.setdefault("num_streams", obj.num_streams)
    np.savez_compressed(
        target,
        samples=obj.samples,
        sample_rate_hz=np.asarray(obj.sample_rate_hz, dtype=np.float64),
        center_frequency_hz=np.asarray(np.nan if obj.center_frequency_hz is None else obj.center_frequency_hz),
        metadata_json=np.asarray(json.dumps(_json_safe(meta), ensure_ascii=False, sort_keys=True)),
        tx_id=np.asarray(obj.tx_id or ""),
    )
    return target


def qpsk_waveform(num_symbols: int = 512, *, tx_id: str | None = None, samples_per_symbol: int = 8, sample_rate_hz: float = 1.0e6,
                  seed: int = 0, amplitude: float = 1.0, center_frequency_hz: float | None = None,
                  phase_offset_rad: float = 0.0) -> Waveform:
    """Generate a deterministic rectangular-pulse QPSK baseband waveform."""
    if int(num_symbols) <= 0 or int(samples_per_symbol) <= 0:
        raise ValueError("num_symbols and samples_per_symbol must be positive")
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 4, size=int(num_symbols))
    phases = phase_offset_rad + (np.pi / 4.0) + symbols * (np.pi / 2.0)
    constellation = float(amplitude) * np.exp(1j * phases)
    samples = np.repeat(constellation, int(samples_per_symbol)).astype(np.complex64)
    return Waveform(samples=samples, sample_rate_hz=sample_rate_hz, center_frequency_hz=center_frequency_hz, tx_id=tx_id,
                    metadata={"generator": "qpsk_waveform", "num_symbols": int(num_symbols),
                              "samples_per_symbol": int(samples_per_symbol), "seed": int(seed)})
