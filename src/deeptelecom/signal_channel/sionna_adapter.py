# Adapted from DeepTelecom_Partial af1c173fb434a759eab0b4e1be703936e9784935 (Apache-2.0).
# Modified to preserve axes, recover flat CSI, validate archives and expose interpolation.
"""Adapters for link-resolved Sionna artifact replay. No RT import at module load."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import _io as io_contract
from ._io import MAX_ITEMS, MAX_SAMPLES, MAX_WORK, array, count, identifier, number, vector
from .channels import (
    ChannelPath,
    LinkChannel,
    TimeVaryingFlatChannel,
    _length,
    _samples_1d,
    _snapshot_indices,
    _taps,
)
from .waveforms import FS_KEYS


def _cir(gains, delays):
    a = array(gains, "path gains", dtype=complex, ranks=(1, 2))
    t = vector(delays, "delays", dtype=float)
    count(len(t), "paths", upper=65536)
    if a.shape[-1] != len(t) or np.any(t < 0):
        raise ValueError("path count or delay mismatch")
    return a, t


def cir_to_cfr(path_gains, path_delays_s, frequencies_hz):
    """Ideal continuous delays at baseband frequency offsets, on [P] or [T,P]."""
    a, t = _cir(path_gains, path_delays_s)
    f = vector(frequencies_hz, "frequency offsets", dtype=float)
    if a.size * len(f) > MAX_WORK or (a.size // t.size) * len(f) > MAX_ITEMS:
        raise ValueError("CFR exceeds numerical budget")
    width = max(1, 1_048_576 // t.size)
    result = np.empty((*a.shape[:-1], len(f)), complex)
    for start in range(0, len(f), width):
        part = slice(start, start + width)
        result[..., part] = a @ np.exp(-2j * np.pi * t[:, None] * f[part])
    return array(result, "CFR")


def cir_samples_to_cfr(cir, *, sampling_rate_hz, n_fft=None, path_axis=-1):
    """FFT of uniform impulse samples. Reject accidental tap truncation."""
    h = array(cir, "CIR", dtype=complex, ranks=(1, 2))
    axis = count(path_axis, "path_axis", -h.ndim, h.ndim - 1)
    h = np.moveaxis(h, axis, -1)
    n = h.shape[-1] if n_fft is None else count(n_fft, "n_fft", h.shape[-1])
    if h.size // h.shape[-1] * n > MAX_ITEMS:
        raise ValueError("FFT exceeds numerical budget")
    fs = number(sampling_rate_hz, "sampling_rate_hz", positive=True)
    return np.fft.fftfreq(n, 1 / fs), array(np.fft.fft(h, n), "CFR", dtype=np.complex64)


def pathloss_db_to_gain(pathloss_db, *, phase_rad=0.0):
    loss = array(pathloss_db, "pathloss_db", dtype=float)
    phase = array(phase_rad, "phase_rad", dtype=float)
    if np.prod(np.broadcast_shapes(loss.shape, phase.shape), dtype=object) > MAX_ITEMS:
        raise ValueError("excessive path loss broadcast")
    with np.errstate(over="ignore"):
        gain = 10 ** (-loss / 20) * np.exp(1j * phase)
    return array(gain, "voltage gain", dtype=complex)


@dataclass
class TimeVaryingMultipathChannel:
    """CSI indexed by emission time for compatibility with the original channel.

    Select gain_clock='arrival' for y[n] = sum_p h[n,p] x[n-d_p].
    With a snapshot clock, support must span the requested gain indices.
    """

    path_gains: np.ndarray
    delay_samples: np.ndarray
    sample_rate_hz: float
    tx_id: str | None = None
    rx_id: str | None = None
    path_delays_s: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    snapshot_rate_hz: float | None = None
    gain_clock: str = "emission"

    def __post_init__(self):
        self.sample_rate_hz = number(self.sample_rate_hz, "sample_rate_hz", positive=True)
        self.path_gains = np.atleast_2d(
            array(self.path_gains, "gains", dtype=complex, ranks=(1, 2))
        )
        samples = vector(self.delay_samples, "delay samples", dtype=float)
        count(len(samples), "paths", upper=65536)
        if len(samples) != self.path_gains.shape[1] or np.any(
            (samples < 0) | (samples > MAX_SAMPLES) | (samples != np.rint(samples))
        ):
            raise ValueError("delay samples must be whole numbers matching the path axis")
        self.delay_samples = samples.astype(np.int64)
        if self.path_delays_s is not None:
            _, self.path_delays_s = _cir(self.path_gains, self.path_delays_s)
            exact = self.path_delays_s * self.sample_rate_hz
            if np.any(exact > MAX_SAMPLES) or np.any(abs(exact - samples) > 0.500000001):
                raise ValueError("inconsistent path delays")
        if self.snapshot_rate_hz is not None:
            self.snapshot_rate_hz = number(self.snapshot_rate_hz, "snapshot_rate_hz", positive=True)
        if self.gain_clock not in {"emission", "arrival"}:
            raise ValueError("choose emission or arrival clock")

    @property
    def exact_delays(self):
        return (
            self.delay_samples
            if self.path_delays_s is None
            else self.path_delays_s * self.sample_rate_hz
        )

    @property
    def max_delay_samples(self):
        return int(np.ceil(self.exact_delays.max()))

    def gains_at(self, num_samples):
        n = count(num_samples, "num_samples", upper=MAX_ITEMS)
        m, p = self.path_gains.shape
        if n * p > MAX_ITEMS:
            raise ValueError("CSI expansion exceeds budget")
        x = _snapshot_indices(m, n, self.sample_rate_hz, self.snapshot_rate_hz)
        source = np.arange(m)
        values = np.empty((n, p), complex)
        for j in range(p):
            values[:, j] = np.interp(x, source, self.path_gains[:, j])
        return values

    def propagate(self, samples, *, output_length=None):
        x = _samples_1d(samples, self.sample_rate_hz)
        full = len(x) + self.max_delay_samples
        n = _length(output_length, full)
        arrival = self.gain_clock == "arrival"
        h = self.gains_at(full if arrival else len(x))
        y = np.zeros(n, complex)
        for j, d in enumerate(self.exact_delays):
            for offset, weight in _taps(d):
                size = min(len(x), n - offset)
                if size > 0:
                    start = offset if arrival else 0
                    y[offset : offset + size] += h[start : start + size, j] * x[:size] * weight
        return array(y, "multipath output", dtype=np.complex64)

    apply = propagate

    def cfr(self, frequencies_hz):
        delays = (
            self.path_delays_s
            if self.path_delays_s is not None
            else self.delay_samples / self.sample_rate_hz
        )
        return cir_to_cfr(self.path_gains, delays, frequencies_hz)


@dataclass
class SionnaChannelArtifact:
    tx_id: str
    rx_id: str
    sample_rate_hz: float
    path_gains: np.ndarray | None = None
    path_delays_s: np.ndarray | None = None
    pathloss_db: np.ndarray | None = None
    frequencies_hz: np.ndarray | None = None
    cfr: np.ndarray | None = None
    link: LinkChannel | None = None
    time_varying_link: TimeVaryingMultipathChannel | TimeVaryingFlatChannel | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        identifier(self.tx_id, "tx_id")
        identifier(self.rx_id, "rx_id")
        self.sample_rate_hz = number(self.sample_rate_hz, "sample_rate_hz", positive=True)
        if self.pathloss_db is not None:
            self.pathloss_db = array(self.pathloss_db, "path loss", dtype=float, ranks=(0, 1, 2))
        if self.path_gains is not None:
            self.path_gains = array(self.path_gains, "path gains", dtype=complex, ranks=(1, 2))
        if self.path_delays_s is not None:
            self.path_gains, self.path_delays_s = _cir(self.path_gains, self.path_delays_s)
        io_contract.metadata_json(self.metadata)

    def channel(self):
        if self.time_varying_link is not None:
            return self.time_varying_link
        if self.link is not None:
            return self.link
        raise ValueError("artifact contains no channel representation")


def artifact_from_cir(
    path_gains,
    path_delays_s,
    *,
    sample_rate_hz,
    tx_id,
    rx_id,
    pathloss_db=None,
    metadata: Mapping[str, Any] | None = None,
    snapshot_rate_hz=None,
    gain_clock="emission",
):
    gains, delays = _cir(path_gains, path_delays_s)
    fs = number(sample_rate_hz, "sample_rate_hz", positive=True)
    if np.any(delays * fs > MAX_SAMPLES):
        raise ValueError("delay exceeds sample budget")
    samples = np.rint(delays * fs).astype(np.int64)
    meta = dict(metadata or {})
    if gains.ndim == 1:
        if snapshot_rate_hz is not None or gain_clock != "emission":
            raise ValueError("the gain clock only applies to a time-dependent channel")
        paths = [
            ChannelPath(complex(a), int(d), path_id=f"path-{i}", delay_seconds=float(t))
            for i, (a, d, t) in enumerate(zip(gains, samples, delays, strict=True))
        ]
        link = LinkChannel(paths, fs, tx_id, rx_id)
        return SionnaChannelArtifact(
            tx_id, rx_id, fs, gains, delays, pathloss_db, link=link, metadata=meta
        )
    tv = TimeVaryingMultipathChannel(
        gains, samples, fs, tx_id, rx_id, delays, meta, snapshot_rate_hz, gain_clock
    )
    return SionnaChannelArtifact(
        tx_id, rx_id, fs, gains, delays, pathloss_db, time_varying_link=tv, metadata=meta
    )


def artifact_from_csi(
    coefficients, *, sample_rate_hz, tx_id, rx_id, metadata=None, snapshot_rate_hz=None
):
    coeff = vector(coefficients, "one-link CSI", dtype=complex)
    flat = TimeVaryingFlatChannel(coeff, sample_rate_hz, tx_id, rx_id, snapshot_rate_hz)
    return SionnaChannelArtifact(
        tx_id,
        rx_id,
        sample_rate_hz,
        path_gains=coeff,
        time_varying_link=flat,
        metadata=dict(metadata or {}),
    )


def _index(v, n):
    if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or not 0 <= v < n:
        raise IndexError("link or port outside artifact axes")
    return int(v)


def _selection(x, rx_index, tx_index, rx_port, tx_port, *, shared=False):
    """Keep [T,P] intact. Sionna uses [R,A,X,B,P,(T)] for explicit antennas."""
    x = np.asarray(x)
    if x.ndim <= 2:
        if not shared:
            for v in (rx_index, tx_index, rx_port, tx_port):
                _index(v, 1)
        return x
    if x.ndim in (3, 4):
        if not shared:
            _index(rx_port, 1)
            _index(tx_port, 1)
        i, j = _index(rx_index, x.shape[-3]), _index(tx_index, x.shape[-2])
        return x[..., i, j, :]
    if x.ndim in (5, 6):
        key = tuple(
            _index(selector, size)
            for selector, size in zip(
                (rx_index, rx_port, tx_index, tx_port), x.shape[:4], strict=True
            )
        )
        selected = x[key]
        if selected.ndim == 2:
            return selected[:, 0] if selected.shape[1] == 1 else selected.T
        return selected
    raise ValueError("unsupported Sionna path layout")


def _extract_sionna_link_array(values, *, rx_index, tx_index, rx_port=0, tx_port=0):
    return _selection(values, rx_index, tx_index, rx_port, tx_port, shared=True)


def _strip_padding(a, t):
    t = vector(t, "path delays", dtype=float)
    if a.shape[-1] != len(t) or np.any((t < 0) & (t != -1)):
        raise ValueError("bad path delay axis")
    valid = t >= 0
    if not valid.any() or np.any(a[..., ~valid] != 0):
        raise ValueError("no valid paths or nonzero padding")
    return a[..., valid], t[valid]


def _with_cfr(artifact, freq, stored=None):
    if freq is None:
        if stored is not None:
            raise ValueError("missing frequency axis")
        return artifact
    if artifact.path_delays_s is None:
        raise ValueError("a flat CSI trace has no path-resolved frequency axis")
    freq = vector(freq, "frequency offsets", dtype=float)
    if len(np.unique(freq)) != len(freq):
        raise ValueError("duplicate frequency offsets")
    expected = cir_to_cfr(artifact.path_gains, artifact.path_delays_s, freq)
    if stored is not None:
        h = array(stored, "stored CFR", dtype=complex)
        if h.shape != expected.shape or not np.allclose(
            h, expected, rtol=2e-6, atol=1e-11 * abs(expected).max()
        ):
            raise ValueError("stored CFR disagrees with CIR")
    artifact.frequencies_hz = freq
    artifact.cfr = expected
    return artifact


def load_sionna_artifact(
    path: str | Path,
    *,
    tx_id=None,
    rx_id=None,
    sample_rate_hz=None,
    rx_index=0,
    tx_index=0,
    path_gain_key=None,
    delay_key=None,
    pathloss_key=None,
    frequency_key=None,
    rx_port=0,
    tx_port=0,
    csi_key=None,
):
    """Read one link. Reject missing axes and conflicting IDs or sample clocks."""
    source = Path(path)
    if source.suffix.lower() not in {".mat", ".npz"}:
        raise ValueError("Sionna artifacts must be MAT or NPZ")
    gkeys = ("path_gains", "path_coefficients", "cir_coefficients", "a", "gains")
    dkeys = ("path_delays_s", "path_delays", "delays_s", "tau", "tau_s", "delays")
    fkeys = ("frequencies_hz", "freq_axis_hz", "frequencies", "offsets_hz")
    lkeys = ("pathloss_db", "path_loss_db", "pathloss", "path_loss")
    ckeys = ("csi", "csi_one_way", "channel", "h")
    rates = (*FS_KEYS, "rt_cir_sampling_frequency_hz")
    data = io_contract.fields(
        source,
        (
            *gkeys,
            *dkeys,
            *fkeys,
            *lkeys,
            *ckeys,
            *rates,
            "frequency_hz",
            "metadata_json",
            "cfr",
            "tx_id",
            "rx_id",
            "snapshot_rate_hz",
            "gain_clock",
            "valid",
            path_gain_key,
            delay_key,
            pathloss_key,
            frequency_key,
            csi_key,
        ),
    )
    ids = []
    for supplied, k in ((tx_id, "tx_id"), (rx_id, "rx_id")):
        if k in data:
            saved = io_contract.text(data[k], k)
            if supplied is not None and saved != supplied:
                raise ValueError(f"conflicting {k}")
            supplied = saved
        ids.append(identifier(supplied, k))
    fs = io_contract.scalar(data, sample_rate_hz, rates, "sample_rate_hz")
    rate = io_contract.scalar(data, None, ("snapshot_rate_hz",), "snapshot_rate_hz", optional=True)
    clock = io_contract.text(data.get("gain_clock", "emission"), "gain_clock")

    def pick(key, aliases):
        name = io_contract.choose(data, key, aliases, required=False)
        return data[name] if name else None

    g = pick(path_gain_key, gkeys)
    t = pick(delay_key, dkeys)
    coeff = pick(csi_key, ckeys)
    loss = pick(pathloss_key, lkeys)
    freq = pick(frequency_key, fkeys)
    if freq is None and "frequency_hz" in data and data["frequency_hz"].size > 1:
        freq = data["frequency_hz"]
    meta = io_contract.metadata(data)
    if "metadata_json" not in data:
        meta.update(
            source_path=source.name,
            rx_index=int(rx_index),
            tx_index=int(tx_index),
            rx_port=int(rx_port),
            tx_port=int(tx_port),
        )
    select = (rx_index, tx_index, rx_port, tx_port)
    if loss is not None:
        loss = _selection(loss, *select, shared=True)
    kw = dict(tx_id=ids[0], rx_id=ids[1], sample_rate_hz=fs, metadata=meta, snapshot_rate_hz=rate)
    if csi_key is not None and (delay_key is not None or path_gain_key is not None):
        raise ValueError("choose a CSI or CIR representation")
    if csi_key is not None:
        g = t = None
    elif path_gain_key is not None or delay_key is not None:
        coeff = None
    # v0 stored normalized flat CSI under path_gains with IDs but no delays.
    if (
        t is None
        and g is not None
        and coeff is None
        and "path_gains" in data
        and {"tx_id", "rx_id", "metadata_json"} <= data.keys()
    ):
        coeff, g = g, None
    if g is not None and t is not None and coeff is None:
        a = _selection(g, *select)
        delays = _selection(t, *select, shared=True)
        if (
            source.suffix.lower() == ".mat"
            and a.ndim == 2
            and 1 in a.shape
            and a.size == delays.size
        ):
            a = a.reshape(-1)
        if "valid" in data:
            mask = _selection(data["valid"], *select, shared=True)
            if mask.shape != delays.shape or not np.array_equal(mask, delays >= 0):
                raise ValueError("valid mask disagrees with delays")
        a, delays = _strip_padding(a, delays)
        artifact = artifact_from_cir(a, delays, pathloss_db=loss, gain_clock=clock, **kw)
    elif coeff is not None and g is None and t is None:
        flat = _selection(coeff, *select)
        artifact = artifact_from_csi(flat, **kw)
        if loss is not None:
            artifact.pathloss_db = array(loss, "path loss", dtype=float, ranks=(0, 1, 2))
    else:
        raise ValueError("ambiguous or incomplete CIR/CSI, specify a complete representation")
    stored = data.get("cfr")
    if stored is not None:
        stored = _selection(stored, *select)
        if (
            source.suffix.lower() == ".mat"
            and stored.ndim == 2
            and 1 in stored.shape
            and artifact.link
        ):
            stored = stored.reshape(-1)
    return _with_cfr(artifact, freq, stored)


def save_sionna_artifact(path: str | Path, artifact: SionnaChannelArtifact) -> Path:
    """Persist a replayable numeric archive without pickles or silently overwriting."""
    channel = artifact.channel()
    if (
        channel.tx_id != artifact.tx_id
        or channel.rx_id != artifact.rx_id
        or channel.sample_rate_hz != artifact.sample_rate_hz
    ):
        raise ValueError("channel identity disagrees with artifact")
    payload = dict(
        tx_id=artifact.tx_id,
        rx_id=artifact.rx_id,
        sample_rate_hz=artifact.sample_rate_hz,
        metadata_json=io_contract.metadata_json(artifact.metadata),
    )
    gains = array(artifact.path_gains, "gains", dtype=complex)
    if isinstance(channel, TimeVaryingFlatChannel):
        if artifact.path_delays_s is not None or not np.array_equal(
            gains.astype(np.complex64), channel.gains
        ):
            raise ValueError("inconsistent flat CSI")
        payload["path_gains"] = gains
    else:
        gains, delays = _cir(gains, artifact.path_delays_s)
        if isinstance(channel, TimeVaryingMultipathChannel):
            payload["gain_clock"] = channel.gain_clock
            actual, seconds = channel.path_gains, channel.path_delays_s
        else:
            if any(p.doppler_hz != 0 for p in channel.paths):
                raise ValueError("static CIR cannot encode per-path Doppler")
            actual = [p.effective_gain() for p in channel.paths]
            seconds = [p.delay_seconds for p in channel.paths]
        if not np.array_equal(actual, gains) or not np.array_equal(seconds, delays):
            raise ValueError("artifact differs from its channel")
        payload.update(path_gains=gains, path_delays_s=delays)
    if getattr(channel, "snapshot_rate_hz", None) is not None:
        payload["snapshot_rate_hz"] = channel.snapshot_rate_hz
    if artifact.pathloss_db is not None:
        payload["pathloss_db"] = array(
            artifact.pathloss_db, "path loss", dtype=float, ranks=(0, 1, 2)
        )
    _with_cfr(artifact, artifact.frequencies_hz, artifact.cfr)
    if artifact.cfr is not None:
        payload.update(cfr=artifact.cfr, frequencies_hz=artifact.frequencies_hz)
    return io_contract.write_npz(path, payload)


def solve_sionna_link(
    scene,
    *,
    tx_id,
    rx_id,
    sample_rate_hz,
    carrier_frequency_hz=None,
    rx_index=0,
    tx_index=0,
    max_depth=2,
    los=True,
    specular_reflection=True,
    diffuse_reflection=False,
    diffraction=False,
    edge_diffraction=False,
    refraction=False,
    synthetic_array=False,
    rx_port=0,
    tx_port=0,
    samples_per_src=100_000,
    seed=42,
):
    """Use an already initialized RT 2.2.1 scene. Restore any temporary carrier change."""
    from importlib.metadata import version

    fs = number(sample_rate_hz, "sample_rate_hz", positive=True)
    identifier(tx_id, "tx_id")
    identifier(rx_id, "rx_id")
    depth = count(max_depth, "max_depth", 0, 8)
    rays = count(samples_per_src, "samples_per_src", 1, 1_000_000)
    seed = count(seed, "seed", 0, 2**31 - 1)
    flags = dict(
        los=los,
        specular_reflection=specular_reflection,
        diffuse_reflection=diffuse_reflection,
        diffraction=diffraction,
        edge_diffraction=edge_diffraction,
        refraction=refraction,
        synthetic_array=synthetic_array,
    )
    if not all(type(v) is bool for v in flags.values()) or (edge_diffraction and not diffraction):
        raise ValueError("invalid PathSolver flags")
    if version("sionna-rt") != "2.2.1":
        raise ValueError("live channel requires Sionna RT 2.2.1")
    from sionna.rt import PathSolver

    inputs = len(scene.transmitters)
    outputs = len(scene.receivers)
    _index(rx_index, outputs)
    _index(tx_index, inputs)
    nr, nt = scene.rx_array.num_ant, scene.tx_array.num_ant
    _index(rx_port, nr)
    _index(tx_port, nt)
    if (
        inputs * outputs * nr * nt > 300000
        or inputs * rays * (1 if synthetic_array else nt) * (depth + 1) > 64_000_000
    ):
        raise ValueError("live link exceeds computation budget")
    original = float(scene.frequency[0])
    fc = (
        original
        if carrier_frequency_hz is None
        else number(carrier_frequency_hz, "carrier_frequency_hz", positive=True)
    )
    try:
        if carrier_frequency_hz is not None:
            scene.frequency = fc
        if not np.isclose(float(scene.frequency[0]), fc, rtol=1e-7, atol=0):
            raise ValueError("Sionna did not apply the requested carrier")
        paths = PathSolver()(
            scene,
            max_depth=depth,
            samples_per_src=rays,
            max_num_paths_per_src=8 * rays,
            seed=seed,
            **flags,
        )
        a, t = paths.cir(sampling_frequency=fs, normalize_delays=False, out_type="numpy")
    finally:
        if carrier_frequency_hz is not None:
            scene.frequency = original
    selectors = (rx_index, tx_index, rx_port, tx_port)
    gains, tau = _strip_padding(_selection(a, *selectors), _selection(t, *selectors, shared=True))
    if not np.any(gains):
        raise ValueError("selected link has no energy")
    meta = dict(
        backend="sionna.rt.PathSolver",
        max_depth=depth,
        carrier_frequency_hz=fc,
        rx_index=int(rx_index),
        tx_index=int(tx_index),
        rx_port=int(rx_port),
        tx_port=int(tx_port),
        path_count=int(tau.size),
        seed=seed,
        samples_per_src=rays,
        flags=flags,
    )
    artifact = artifact_from_cir(
        gains, tau, sample_rate_hz=fs, tx_id=tx_id, rx_id=rx_id, metadata=meta
    )
    return _with_cfr(artifact, np.fft.fftfreq(1024, d=1 / fs))
