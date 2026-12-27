# Adapted from DeepTelecom_Partial af1c173fb434a759eab0b4e1be703936e9784935 (Apache-2.0).
# Modified for bounded input, explicit axes, finite IQ, portable provenance and round trips.
"""Complex baseband samples with acquisition metadata. Axis order is [sample, stream]."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import _io as io_contract

SAMPLE_KEYS = ("samples", "waveform", "iq", "y", "signal", "y_clean")
FS_KEYS = ("sample_rate_hz", "sample_rate", "Fs", "fs")
FC_KEYS = ("center_frequency_hz", "center_frequency", "carrier_frequency_hz")


def _coerce_complex(samples, layout="auto"):
    x = io_contract.array(samples, "samples", ranks=(1, 2))
    if layout == "auto":
        if not np.iscomplexobj(x) and x.ndim == 2 and 2 in x.shape:
            if x.shape == (2, 2):
                raise ValueError("ambiguous IQ axes, set layout explicitly")
            layout = "iq_rows" if x.shape[0] == 2 else "iq_columns"
        else:
            layout = "samples_first"
    if layout == "iq_interleaved":
        if x.ndim != 1 or x.size % 2 or np.iscomplexobj(x):
            raise ValueError("expected real interleaved IQ pairs")
        x = x.reshape(-1, 2)
        layout = "iq_columns"
    if layout in ("iq_rows", "iq_columns"):
        if x.ndim != 2 or np.iscomplexobj(x):
            raise ValueError("IQ pairs require a real matrix")
        if layout == "iq_rows":
            x = x.T
        if x.shape[1] != 2:
            raise ValueError("expected exactly two IQ components")
        x = x[:, 0].astype(float) + 1j * x[:, 1].astype(float)
    elif layout == "streams_first":
        if x.ndim != 2:
            raise ValueError("streams_first needs a matrix")
        x = x.T
    elif layout != "samples_first":
        raise ValueError("unknown IQ layout")
    if x.ndim == 1:
        x = x[:, None]
    io_contract.count(x.shape[0], "samples", upper=io_contract.MAX_SAMPLES)
    io_contract.count(x.shape[1], "streams", upper=256)
    return np.ascontiguousarray(io_contract.array(x, "samples", dtype=np.complex64))


@dataclass
class Waveform:
    samples: np.ndarray
    sample_rate_hz: float
    center_frequency_hz: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tx_id: str | None = None

    def __post_init__(self):
        self.samples = _coerce_complex(self.samples)
        self.sample_rate_hz = io_contract.number(
            self.sample_rate_hz, "sample_rate_hz", positive=True
        )
        if self.center_frequency_hz is not None:
            self.center_frequency_hz = io_contract.number(
                self.center_frequency_hz, "center_frequency_hz", positive=True
            )
        if self.tx_id is not None:
            io_contract.identifier(self.tx_id, "tx_id")
        self.metadata = json.loads(io_contract.metadata_json(self.metadata))

    @property
    def num_samples(self):
        return self.samples.shape[0]

    @property
    def num_streams(self):
        return self.samples.shape[1]

    @property
    def duration_s(self):
        return self.num_samples / self.sample_rate_hz

    def as_1d(self):
        if self.num_streams != 1:
            raise ValueError("select exactly one stream")
        return self.samples[:, 0]


def _csv(raw):
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    values = []
    width = None
    for i, row in enumerate(rows):
        if len(row) not in (1, 2) or width not in (None, len(row)) or i > io_contract.MAX_SAMPLES:
            raise ValueError("expected a consistent one- or two-column IQ CSV")
        width = len(row)
        if i == 0 and tuple(v.strip().lower() for v in row) in {
            ("i", "q"),
            ("real", "imag"),
            ("i",),
            ("samples",),
            ("real",),
        }:
            continue
        values.append(complex(float(row[0]), float(row[1]) if width == 2 else 0.0))
    return np.asarray(values)


def load_waveform(
    path: str | Path,
    *,
    tx_id: str | None = None,
    sample_rate_hz: float | None = None,
    center_frequency_hz: float | None = None,
    technology: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    key: str | None = None,
    iq_keys: tuple[str, str] | None = None,
    layout: str = "auto",
) -> Waveform:
    """Read one explicitly selected complex or IQ array. Rates are Hz.

    IQ rows/columns use real matrices. Complex matrices are never implicitly
    transposed. Separate I and Q variables require iq_keys=(i_name,q_name).
    """
    source = Path(path)
    suffix = source.suffix.lower()
    fields = {}
    if key is not None and (not isinstance(key, str) or not key):
        raise ValueError("key must be a nonempty variable name")
    if key is not None and iq_keys is not None:
        raise ValueError("use either key or iq_keys")
    if suffix in (".bin", ".iq", ".csv"):
        if key is not None or iq_keys is not None or layout != "auto":
            raise ValueError("raw files have a fixed layout")
        if suffix == ".csv":
            samples = _csv(io_contract.file_bytes(source, 32 * 1024**2))
        else:
            raw = io_contract.file_bytes(source, 4 * io_contract.MAX_SAMPLES)
            if len(raw) % 4:
                raise ValueError("raw IQ must use complete little-endian int16 pairs")
            samples = np.frombuffer(raw, dtype="<i2")
            layout = "iq_interleaved"
    else:
        if iq_keys is not None and (
            not isinstance(iq_keys, (tuple, list))
            or len(iq_keys) != 2
            or not all(isinstance(k, str) and k for k in iq_keys)
            or len(set(iq_keys)) != 2
        ):
            raise ValueError("iq_keys must contain two distinct names")
        selected_keys = (
            iq_keys if iq_keys is not None else ((key,) if key is not None else SAMPLE_KEYS)
        )
        allowed = (*selected_keys, *FS_KEYS, *FC_KEYS, "tx_id", "metadata_json")
        fields = io_contract.fields(source, allowed)
        if iq_keys is not None:
            a, b = (io_contract.array(fields[k], k, dtype=float, ranks=(1, 2)) for k in iq_keys)
            if a.shape != b.shape:
                raise ValueError("I and Q must have the same shape")
            samples = a + 1j * b
        else:
            selected = io_contract.choose(fields, key, SAMPLE_KEYS)
            samples = fields[selected]
        if (
            suffix == ".mat"
            and layout in ("auto", "iq_interleaved")
            and samples.ndim == 2
            and 1 in samples.shape
        ):
            samples = samples.reshape(-1)
    fs = io_contract.scalar(fields, sample_rate_hz, FS_KEYS, "sample_rate_hz")
    fc = io_contract.scalar(
        fields, center_frequency_hz, FC_KEYS, "center_frequency_hz", optional=True
    )
    stored = io_contract.text(fields["tx_id"], "tx_id") if "tx_id" in fields else ""
    if stored and tx_id is not None and stored != tx_id:
        raise ValueError("conflicting transmitter IDs")
    data = io_contract.metadata(fields)
    data.setdefault("source_path", source.name)
    if technology is not None:
        data["technology"] = technology
    data.update(metadata or {})
    return Waveform(
        _coerce_complex(samples, layout),
        fs,
        fc,
        data,
        tx_id if tx_id is not None else stored or None,
    )


def write_waveform_npz(
    path: str | Path,
    waveform: Waveform | np.ndarray,
    *,
    sample_rate_hz: float | None = None,
    center_frequency_hz: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write a new canonical archive. Keep the upstream NaN sentinel for missing carrier."""
    if isinstance(waveform, Waveform):
        if sample_rate_hz is not None and sample_rate_hz != waveform.sample_rate_hz:
            raise ValueError("conflicting sample rate")
        if center_frequency_hz is not None and waveform.center_frequency_hz not in (
            None,
            center_frequency_hz,
        ):
            raise ValueError("conflicting carrier")
        fc = waveform.center_frequency_hz if center_frequency_hz is None else center_frequency_hz
        obj = Waveform(
            waveform.samples,
            waveform.sample_rate_hz,
            fc,
            {**waveform.metadata, **(metadata or {})},
            waveform.tx_id,
        )
    else:
        obj = Waveform(waveform, sample_rate_hz, center_frequency_hz, dict(metadata or {}))
    meta = dict(obj.metadata, num_samples=obj.num_samples, num_streams=obj.num_streams)
    return io_contract.write_npz(
        path,
        dict(
            samples=obj.samples,
            sample_rate_hz=obj.sample_rate_hz,
            center_frequency_hz=np.nan
            if obj.center_frequency_hz is None
            else obj.center_frequency_hz,
            metadata_json=io_contract.metadata_json(meta),
            tx_id=obj.tx_id or "",
        ),
    )


def qpsk_waveform(
    num_symbols: int = 512,
    *,
    tx_id: str | None = None,
    samples_per_symbol: int = 8,
    sample_rate_hz: float = 1e6,
    seed: int = 0,
    amplitude: float = 1.0,
    center_frequency_hz: float | None = None,
    phase_offset_rad: float = 0.0,
) -> Waveform:
    """Rectangular QPSK. Integer labels advance by pi/2 from pi/4."""
    n = io_contract.count(num_symbols, "num_symbols")
    sps = io_contract.count(samples_per_symbol, "samples_per_symbol")
    io_contract.count(n * sps, "samples", upper=io_contract.MAX_SAMPLES)
    seed = io_contract.count(seed, "seed", 0, 2**64 - 1)
    phase = io_contract.number(phase_offset_rad, "phase_offset_rad")
    scale = io_contract.number(amplitude, "amplitude", positive=True)
    labels = np.random.default_rng(seed).integers(0, 4, size=n)
    symbols = scale * np.exp(1j * (phase + np.pi / 4 + labels * np.pi / 2))
    return Waveform(
        np.repeat(symbols, sps),
        sample_rate_hz,
        center_frequency_hz,
        dict(
            generator="qpsk_waveform",
            num_symbols=n,
            samples_per_symbol=sps,
            seed=seed,
            amplitude=scale,
            phase_offset_rad=phase,
        ),
        tx_id,
    )
