"""Immutable local waveform binding. Files are only opened on explicit import."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from .bundle import hash_file
from .config import IQSource, SignalConfig
from .scenes import digest


def _raw(values):
    return np.asarray(values, dtype="<c8").tobytes()


def _iq_digest(samples, rate):
    # Same content identity as the upstream MATLAB runner. MAT timestamps do not enter.
    return digest(np.asarray(rate, dtype="<f8").tobytes() + _raw(samples))


def _source(path, tx, c, opts):
    from .signal_channel import load_waveform

    p = Path(path)
    if not p.is_file() or p.stat().st_size > 128 * 2**20:
        raise ValueError("expected a local waveform of at most 128 MiB")
    src = hash_file(p)
    fmt = p.suffix.lower().lstrip(".")
    options = dict(opts)
    if set(options) - {"key", "iq_keys", "layout", "sample_rate_hz"}:
        raise ValueError("unsupported waveform binding option")
    if fmt in {"npy", "csv", "bin", "iq"}:
        options.setdefault("sample_rate_hz", c.channel.radio.sample_rate_hz)
    w = load_waveform(p, tx_id=tx, **options)
    if hash_file(p) != src:
        raise ValueError("waveform changed during import")
    if w.num_samples < c.payload_samples:
        raise ValueError("waveform too short for selected payload")
    values = w.as_1d()
    prefix = _raw(values[: c.payload_samples])
    return IQSource(
        format=fmt,
        sha256=src,
        sha256_samples=_iq_digest(values, w.sample_rate_hz),
        payload_sha256=digest(prefix),
        payload_c64_le=base64.b64encode(prefix).decode("ascii"),
        sample_rate_hz=w.sample_rate_hz,
        source_samples=w.num_samples,
        center_frequency_hz=w.center_frequency_hz,
    )


def bind_waveforms(config, paths, *, options=None):
    """Return a copy with only the selected IQ prefixes, file digests and numeric metadata.

    No paths or executable templates enter a request. Bound plans contain private IQ.
    """
    if not isinstance(config, SignalConfig):
        raise ValueError("expected a SignalConfig")
    c = config.model_copy(deep=True)
    ids = [site.name for site in c.channel.transmitters]
    options = options or {}
    if set(paths) != set(ids) or not set(options) <= set(ids):
        raise ValueError("provide one local waveform for every transmitter")
    if c._original is not None:
        from .signals import parse_signal

        # A replaced source must not leak into the new archive as original.json.
        original = parse_signal(c._original, is_json=c._format == "json")
        if original.waveforms:
            c._original = None
            c._format = "json"
    c.waveforms = {tx: _source(paths[tx], tx, c, options.get(tx, {})) for tx in ids}
    inputs(c)
    return c


def _prefix(source, c):
    radio = c.channel.radio
    if source.sample_rate_hz != radio.sample_rate_hz or (
        source.center_frequency_hz is not None and source.center_frequency_hz != radio.frequency_hz
    ):
        raise ValueError("waveform carrier or sample rate does not match the selected channel")
    raw = base64.b64decode(source.payload_c64_le, validate=True)
    if (
        base64.b64encode(raw).decode("ascii") != source.payload_c64_le
        or digest(raw) != source.payload_sha256
        or len(raw) != 8 * c.payload_samples
        or source.source_samples < c.payload_samples
    ):
        raise ValueError("waveform prefix or payload digest mismatch")
    samples = np.frombuffer(raw, dtype="<c8")
    if (
        source.source_samples == c.payload_samples
        and _iq_digest(samples, source.sample_rate_hz) != source.sha256_samples
    ):
        raise ValueError("waveform complete sample digest mismatch")
    return samples


def inputs(c):
    ids = [site.name for site in c.channel.transmitters]
    fs = c.channel.radio.sample_rate_hz
    if {
        "payload_samples",
        "sample_rate_hz",
        "normalized_correlation",
        "independent_mat_files",
    }.intersection(ids):
        raise ValueError("reserved transmitter name in waveform metadata")
    meta = {}
    values = []
    if c.waveforms:
        if set(c.waveforms) != set(ids):
            raise ValueError("all transmitters must have a bound waveform")
        for tx in ids:
            w = c.waveforms[tx]
            meta[tx] = w.model_dump(exclude={"payload_c64_le"})
            values.append(_prefix(w, c))
        if len({w.sha256 for w in c.waveforms.values()}) != len(ids) or len(
            {w.sha256_samples for w in c.waveforms.values()}
        ) != len(ids):
            raise ValueError("reused waveform or identical waveform samples")
    else:
        from .signal_channel import qpsk_waveform

        for i, tx in enumerate(ids):
            seed = c.waveform_seed + i
            x = qpsk_waveform(
                c.payload_samples, tx_id=tx, samples_per_symbol=1, sample_rate_hz=fs, seed=seed
            ).as_1d()
            values.append(x)
            meta[tx] = dict(
                format="qpsk",
                sha256=digest(_raw(x)),
                sha256_samples=_iq_digest(x, fs),
                payload_sha256=digest(_raw(x)),
                source_samples=len(x),
                seed=seed,
            )
    raw = np.asarray(values, dtype=np.complex64)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite waveform")
    rms = np.sqrt(np.mean(abs(raw.astype(complex)) ** 2, axis=1))
    if np.any(rms <= 0):
        raise ValueError("zero waveform RMS")
    norm = raw / rms[:, None]
    corr = np.abs(norm @ norm.conj().T / c.payload_samples)
    if np.any(np.tril(corr, -1) > 1 - 1e-9):
        raise ValueError("coincident transmitter payloads, including phase or scale copies")
    for j, tx in enumerate(ids):
        meta[tx]["payload_rms_before_normalization"] = float(rms[j])
    meta.update(
        sample_rate_hz=fs,
        payload_samples=c.payload_samples,
        independent_mat_files=bool(
            len(ids) > 1 and c.waveforms and all(w.format == "mat" for w in c.waveforms.values())
        ),
        normalized_correlation=corr.tolist(),
    )
    return raw, norm.astype(np.complex64), meta
