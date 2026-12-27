# Adapted from DeepTelecom_Partial af1c173fb434a759eab0b4e1be703936e9784935 (Apache-2.0).
# Modified for consistent fractional taps, receive-time Doppler and explicit sample clocks.
"""Deterministic complex-baseband link models and coherent multi-station sums."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._io import MAX_SAMPLES, MAX_WORK, array, choose, count, fields, identifier, number, scalar
from .waveforms import FS_KEYS, Waveform

_LIGHT_SPEED_M_S = 299792458.0


def _samples_1d(value, rate=None):
    if isinstance(value, Waveform):
        if rate is not None and value.sample_rate_hz != rate:
            raise ValueError("waveform and link sample clocks differ")
        value = value.as_1d()
    x = array(value, "one stream", dtype=np.complex64, ranks=(1, 2), limit=MAX_SAMPLES)
    if x.ndim == 2 and x.shape[1] != 1:
        raise ValueError("channel input requires one stream")
    return x.reshape(-1)


def _length(length, default):
    return count(default if length is None else length, "output_length", 1, MAX_SAMPLES * 2)


def _taps(delay):
    lower = int(np.floor(delay))
    fraction = delay - lower
    if fraction > 0:
        return ((lower, 1 - fraction), (lower + 1, fraction))
    return ((lower, 1.0),)


@dataclass(frozen=True)
class ChannelPath:
    """One ray. Seconds, when present, specify an exact continuous delay."""

    gain: complex = 1.0 + 0j
    delay_samples: int = 0
    doppler_hz: float = 0.0
    path_id: str = ""
    delay_seconds: float | None = None
    distance_m: float | None = None
    weather_loss_db: float = 0.0

    def __post_init__(self):
        array(self.gain, "gain", dtype=complex, ranks=(0,))
        count(self.delay_samples, "delay_samples", 0, MAX_SAMPLES)
        object.__setattr__(self, "doppler_hz", number(self.doppler_hz, "doppler_hz"))
        object.__setattr__(
            self,
            "weather_loss_db",
            number(self.weather_loss_db, "weather_loss_db", nonnegative=True),
        )
        for name in ("delay_seconds", "distance_m"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, number(v, name, nonnegative=True))

    def effective_gain(self):
        return complex(self.gain) * 10 ** (-float(self.weather_loss_db) / 20)


@dataclass
class LinkChannel:
    paths: list[ChannelPath] = field(default_factory=lambda: [ChannelPath()])
    sample_rate_hz: float = 1.0
    tx_id: str | None = None
    rx_id: str | None = None

    def __post_init__(self):
        self.paths = list(self.paths)
        count(len(self.paths), "paths", upper=65536)
        self.sample_rate_hz = number(self.sample_rate_hz, "sample_rate_hz", positive=True)
        for path in self.paths:
            if not isinstance(path, ChannelPath):
                raise ValueError("expected ChannelPath")
            if abs(path.doppler_hz) >= self.sample_rate_hz / 2:
                raise ValueError("aliased Doppler")
            self._delay(path)

    def _delay(self, path):
        if path.delay_seconds is None:
            return float(path.delay_samples)
        delay = float(path.delay_seconds) * self.sample_rate_hz
        if not np.isfinite(delay) or delay > MAX_SAMPLES:
            raise ValueError("excessive delay")
        if path.delay_samples and abs(path.delay_samples - delay) > 0.500000001:
            raise ValueError("delay in samples disagrees with seconds")
        return delay

    @property
    def max_delay_samples(self):
        return int(np.ceil(max(self._delay(p) for p in self.paths)))

    def discrete_taps(self):
        """Causal two-tap linear interpolation, only for stationary channels."""
        if any(p.doppler_hz for p in self.paths):
            raise ValueError("Doppler links have no single static impulse response")
        taps = np.zeros(self.max_delay_samples + 1, complex)
        for path in self.paths:
            for offset, weight in _taps(self._delay(path)):
                taps[offset] += weight * path.effective_gain()
        return array(taps, "impulse response")

    def propagate(self, samples, *, output_length=None):
        """Apply weather and Doppler at receive time, preserving the delayed tail."""
        x = _samples_1d(samples, self.sample_rate_hz)
        n = _length(output_length, len(x) + self.max_delay_samples)
        if any(p.doppler_hz for p in self.paths):
            if len(x) * len(self.paths) > MAX_WORK:
                raise ValueError("Doppler convolution exceeds budget")
            out = np.zeros(n, complex)
            for path in self.paths:
                for offset, weight in _taps(self._delay(path)):
                    end = min(offset + len(x), n)
                    if end <= offset:
                        continue
                    time = np.arange(offset, end) / self.sample_rate_hz
                    phase = np.exp(2j * np.pi * float(path.doppler_hz) * time)
                    out[offset:end] += path.effective_gain() * weight * x[: end - offset] * phase
        else:
            taps = self.discrete_taps()
            if len(x) * len(taps) > MAX_WORK:
                from scipy.signal import oaconvolve

                result = oaconvolve(x.astype(complex), taps)
            else:
                result = np.convolve(x, taps)
            out = np.pad(result[:n], (0, max(0, n - len(result))))
        return array(out, "receiver signal", dtype=np.complex64)

    apply = propagate

    def frequency_response(self, n_fft=1024, *, mode="sampled"):
        """CFR of the actual discrete filter or the ideal continuous-delay model."""
        n = count(n_fft, "n_fft", upper=MAX_SAMPLES)
        taps = self.discrete_taps()
        if mode == "sampled":
            if len(taps) > n:
                # Fold the impulse response modulo the DFT period. Never truncate.
                folded = np.zeros(n, complex)
                np.add.at(folded, np.arange(len(taps)) % n, taps)
                taps = folded
            h = np.fft.fft(taps, n)
        elif mode == "continuous":
            from .sionna_adapter import cir_to_cfr

            h = cir_to_cfr(
                [p.effective_gain() for p in self.paths],
                [self._delay(p) / self.sample_rate_hz for p in self.paths],
                np.fft.fftfreq(n, 1 / self.sample_rate_hz),
            )
        else:
            raise ValueError("choose sampled or continuous")
        return array(h, "frequency response", dtype=np.complex64)


def _snapshot_indices(size, n, rate, snapshot_rate):
    if snapshot_rate is None:
        return np.linspace(0, size - 1, n)
    at = np.arange(n) * snapshot_rate / rate
    if size > 1 and at[-1] > size - 1 + 1e-9:
        raise ValueError("signal exceeds CSI time support")
    return at


@dataclass
class TimeVaryingFlatChannel:
    """Complex CSI. With no snapshot rate, span the input duration as in v0."""

    gains: np.ndarray
    sample_rate_hz: float = 1.0
    tx_id: str | None = None
    rx_id: str | None = None
    snapshot_rate_hz: float | None = None

    def __post_init__(self):
        self.gains = array(self.gains, "gains", dtype=np.complex64, ranks=(1,))
        self.sample_rate_hz = number(self.sample_rate_hz, "sample_rate_hz", positive=True)
        if self.snapshot_rate_hz is not None:
            self.snapshot_rate_hz = number(self.snapshot_rate_hz, "snapshot_rate_hz", positive=True)

    @property
    def max_delay_samples(self):
        return 0

    def gain_at(self, num_samples):
        n = count(num_samples, "num_samples", upper=MAX_SAMPLES)
        at = _snapshot_indices(len(self.gains), n, self.sample_rate_hz, self.snapshot_rate_hz)
        return np.interp(at, np.arange(len(self.gains)), self.gains).astype(np.complex64)

    def propagate(self, samples, *, output_length=None):
        x = _samples_1d(samples, self.sample_rate_hz)
        n = _length(output_length, len(x))
        y = np.zeros(n, complex)
        usable = min(len(x), n)
        y[:usable] = x[:usable].astype(complex) * self.gain_at(len(x))[:usable]
        return array(y, "flat channel output", dtype=np.complex64)

    apply = propagate


@dataclass
class MultiBaseStationScene:
    """Co-channel baseband superposition with independent circular receiver noise."""

    links: dict = field(default_factory=dict)

    def add_link(self, receiver_id, tx_id, channel):
        identifier(receiver_id, "receiver")
        identifier(tx_id, "transmitter")
        if channel.tx_id not in (None, tx_id) or channel.rx_id not in (None, receiver_id):
            raise ValueError("link IDs disagree")
        self.links.setdefault(receiver_id, {})[tx_id] = channel

    def propagate(
        self, tx_waveforms, *, receiver_ids=None, noise_std=0.0, seed=0, return_contributions=False
    ):
        sigma = number(noise_std, "noise_std", nonnegative=True)
        rng = np.random.default_rng(count(seed, "seed", 0, 2**64 - 1))
        selected = list(self.links if receiver_ids is None else receiver_ids)
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= set(self.links)
        ):
            raise ValueError("unknown or duplicate receivers")
        available = set().union(*(self.links[r] for r in selected))
        if not tx_waveforms or not set(tx_waveforms) <= available:
            raise ValueError("each active transmitter needs a configured link")
        carriers = {x.center_frequency_hz for x in tx_waveforms.values() if isinstance(x, Waveform)}
        if len(carriers) > 1:
            raise ValueError("carrier mismatch, downconvert waveforms before mixing")
        clocks = {
            ch.sample_rate_hz
            for r in selected
            for t, ch in self.links[r].items()
            if t in tx_waveforms
        }
        if len(clocks) != 1:
            raise ValueError("links must share a sample clock")
        outputs = {}
        contributions = {}
        allocated = 0
        for r in selected:
            pieces = {}
            for t, ch in self.links[r].items():
                if t not in tx_waveforms:
                    continue
                x = tx_waveforms[t]
                if isinstance(x, Waveform) and x.tx_id not in (None, t):
                    raise ValueError("waveform transmitter ID disagrees with mapping")
                allocated += len(_samples_1d(x, ch.sample_rate_hz)) + ch.max_delay_samples
                if allocated > 4 * MAX_SAMPLES:
                    raise ValueError("mixed output exceeds sample budget")
                pieces[t] = ch.propagate(x)
            if not pieces:
                raise ValueError("receiver has no active transmitters")
            y = np.zeros(max(map(len, pieces.values())), complex)
            for x in pieces.values():
                y[: len(x)] += x
            if sigma:
                y += (
                    sigma
                    / np.sqrt(2)
                    * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
                )
            outputs[r] = array(y, "received mixture", dtype=np.complex64)
            if return_contributions:
                contributions[r] = pieces
        return (outputs, contributions) if return_contributions else outputs

    receive = propagate


def free_space_path(
    tx_position_m,
    rx_position_m,
    *,
    sample_rate_hz,
    carrier_frequency_hz,
    path_id="los",
    min_distance_m=1e-3,
):
    tx = array(tx_position_m, "tx_position_m", dtype=float, ranks=(1,))
    rx = array(rx_position_m, "rx_position_m", dtype=float, ranks=(1,))
    if tx.size != 3 or rx.size != 3:
        raise ValueError("three coordinates required")
    distance = float(np.linalg.norm(rx - tx))
    if distance < number(min_distance_m, "min_distance_m", positive=True):
        raise ValueError("endpoints too close for free-space path")
    fs = number(sample_rate_hz, "sample_rate_hz", positive=True)
    fc = number(carrier_frequency_hz, "carrier_frequency_hz", positive=True)
    delay = distance / _LIGHT_SPEED_M_S
    if not np.isfinite(delay * fs) or delay * fs > MAX_SAMPLES:
        raise ValueError("excessive propagation delay")
    gain = _LIGHT_SPEED_M_S / (4 * np.pi * distance * fc) * np.exp(-2j * np.pi * fc * delay)
    return ChannelPath(
        gain=complex(gain),
        delay_samples=round(delay * fs),
        delay_seconds=delay,
        distance_m=distance,
        path_id=path_id,
    )


def load_time_varying_csi(
    path: str | Path,
    *,
    tx_id=None,
    rx_id=None,
    sample_rate_hz=None,
    key=None,
    column=0,
    normalize=False,
    snapshot_rate_hz=None,
):
    """Use a single explicit column of a [time,link] trace. No axis flattening."""
    aliases = ("csi_one_way", "csi", "gains", "channel", "h", "samples")
    data = fields(path, (*((key,) if key is not None else aliases), *FS_KEYS, "snapshot_rate_hz"))
    gains = array(data[choose(data, key, aliases)], "CSI", dtype=complex, ranks=(1, 2))
    if Path(path).suffix.lower() == ".mat" and gains.ndim == 2 and 1 in gains.shape:
        gains = gains.reshape(-1)
    if gains.ndim == 1:
        gains = gains[:, None]
    i = count(column, "column", 0, gains.shape[1] - 1)
    gains = gains[:, i]
    if normalize:
        scale = np.linalg.norm(gains) / np.sqrt(len(gains))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("cannot normalize empty or nonfinite power")
        gains = gains / scale
    fs = scalar(data, sample_rate_hz, FS_KEYS, "sample_rate_hz")
    snapshot = scalar(
        data, snapshot_rate_hz, ("snapshot_rate_hz",), "snapshot_rate_hz", optional=True
    )
    return TimeVaryingFlatChannel(gains, fs, tx_id, rx_id, snapshot)
