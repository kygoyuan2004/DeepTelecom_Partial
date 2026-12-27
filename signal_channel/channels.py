"""Explicit propagation channels for the communication branch.

The core model is a sum of delayed, Doppler-shifted paths. It is deliberately
small and NumPy-only so it can serve as a deterministic reference backend
before replacing individual links with Sionna RT path-level channels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_LIGHT_SPEED_M_S = 299_792_458.0


def _samples_1d(value: Any) -> np.ndarray:
    if hasattr(value, "samples"):
        value = value.samples
    arr = np.asarray(value)
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise ValueError(f"channel input must be one stream, got shape {arr.shape}")
        arr = arr[:, 0]
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"channel input must be non-empty [N], got shape {arr.shape}")
    return np.asarray(arr, dtype=np.complex64)


@dataclass(frozen=True)
class ChannelPath:
    """One propagation path.

    ``delay_samples`` is rounded to the nearest sample for the reference
    discrete-time backend. ``delay_seconds`` and ``distance_m`` retain geometry
    provenance when a path came from a scene solver.
    """

    gain: complex = 1.0 + 0.0j
    delay_samples: int = 0
    doppler_hz: float = 0.0
    path_id: str = ""
    delay_seconds: float | None = None
    distance_m: float | None = None
    weather_loss_db: float = 0.0

    def __post_init__(self) -> None:
        if int(self.delay_samples) < 0:
            raise ValueError("delay_samples must be non-negative")
        if not np.isfinite(float(self.doppler_hz)):
            raise ValueError("doppler_hz must be finite")
        if self.delay_seconds is not None and float(self.delay_seconds) < 0:
            raise ValueError("delay_seconds must be non-negative")
        if not np.isfinite(float(self.weather_loss_db)) or float(self.weather_loss_db) < 0:
            raise ValueError("weather_loss_db must be finite and non-negative")

    def effective_gain(self) -> complex:
        return complex(self.gain) * (10.0 ** (-float(self.weather_loss_db) / 20.0))


@dataclass
class LinkChannel:
    """Static multipath link with optional per-path Doppler shifts."""

    paths: list[ChannelPath] = field(default_factory=lambda: [ChannelPath()])
    sample_rate_hz: float = 1.0
    tx_id: str | None = None
    rx_id: str | None = None

    def __post_init__(self) -> None:
        self.paths = list(self.paths)
        if not self.paths:
            raise ValueError("LinkChannel requires at least one path")
        self.sample_rate_hz = float(self.sample_rate_hz)
        if self.sample_rate_hz <= 0 or not np.isfinite(self.sample_rate_hz):
            raise ValueError("sample_rate_hz must be finite and positive")

    @property
    def max_delay_samples(self) -> int:
        delays = []
        for path in self.paths:
            delay = float(path.delay_samples)
            if path.delay_seconds is not None:
                delay = float(path.delay_seconds) * self.sample_rate_hz
            delays.append(delay)
        return int(np.ceil(max(delays)))

    def propagate(self, samples: Any, *, output_length: int | None = None) -> np.ndarray:
        """Apply all paths and return a complex64 received sequence."""
        x = _samples_1d(samples)
        n_out = x.size + self.max_delay_samples
        if output_length is not None:
            if int(output_length) <= 0:
                raise ValueError("output_length must be positive")
            n_out = int(output_length)
        y = np.zeros(n_out, dtype=np.complex128)
        n = np.arange(x.size, dtype=np.float64)
        for path in self.paths:
            delay_float = float(path.delay_samples)
            if path.delay_seconds is not None:
                delay_float = float(path.delay_seconds) * self.sample_rate_hz
            if delay_float < 0 or delay_float >= n_out:
                continue
            delay = int(np.floor(delay_float))
            fraction = delay_float - delay
            stop = min(x.size, n_out - delay)
            if stop <= 0:
                continue
            phase = np.exp(1j * 2.0 * np.pi * float(path.doppler_hz) * n[:stop] / self.sample_rate_hz)
            contribution = path.effective_gain() * x[:stop] * phase
            y[delay:delay + stop] += contribution * (1.0 - fraction)
            if fraction > 0 and delay + 1 < n_out:
                second_stop = min(stop, n_out - delay - 1)
                y[delay + 1:delay + 1 + second_stop] += contribution[:second_stop] * fraction
        return y.astype(np.complex64)

    apply = propagate

    def frequency_response(self, n_fft: int = 1024) -> np.ndarray:
        """Return the sampled static frequency response for zero-Doppler paths."""
        if int(n_fft) <= 0:
            raise ValueError("n_fft must be positive")
        frequencies = np.fft.fftfreq(int(n_fft), d=1.0 / self.sample_rate_hz)
        response = np.zeros(int(n_fft), dtype=np.complex128)
        for path in self.paths:
            delay = float(path.delay_samples)
            if path.delay_seconds is not None:
                delay = float(path.delay_seconds) * self.sample_rate_hz
            response += path.effective_gain() * np.exp(-2j * np.pi * frequencies * delay / self.sample_rate_hz)
        return response.astype(np.complex64)


@dataclass
class TimeVaryingFlatChannel:
    """A time-varying flat-fading complex gain sequence."""

    gains: np.ndarray
    sample_rate_hz: float = 1.0
    tx_id: str | None = None
    rx_id: str | None = None

    def __post_init__(self) -> None:
        gains = np.asarray(self.gains)
        if gains.ndim != 1 or gains.size == 0:
            raise ValueError("gains must be a non-empty one-dimensional array")
        self.gains = np.asarray(gains, dtype=np.complex64)
        self.sample_rate_hz = float(self.sample_rate_hz)
        if self.sample_rate_hz <= 0 or not np.isfinite(self.sample_rate_hz):
            raise ValueError("sample_rate_hz must be finite and positive")

    def gain_at(self, num_samples: int) -> np.ndarray:
        """Interpolate stored CSI to ``num_samples`` time samples."""
        n = int(num_samples)
        if n <= 0:
            raise ValueError("num_samples must be positive")
        if self.gains.size == n:
            return self.gains.copy()
        if self.gains.size == 1:
            return np.full(n, self.gains[0], dtype=np.complex64)
        old = np.linspace(0.0, 1.0, self.gains.size)
        new = np.linspace(0.0, 1.0, n)
        real = np.interp(new, old, self.gains.real)
        imag = np.interp(new, old, self.gains.imag)
        return (real + 1j * imag).astype(np.complex64)

    def propagate(self, samples: Any, *, output_length: int | None = None) -> np.ndarray:
        x = _samples_1d(samples)
        n = x.size if output_length is None else int(output_length)
        if n <= 0:
            raise ValueError("output_length must be positive")
        out = np.zeros(n, dtype=np.complex64)
        count = min(n, x.size)
        out[:count] = (x[:count] * self.gain_at(count)).astype(np.complex64)
        return out

    apply = propagate


@dataclass
class MultiBaseStationScene:
    """Many transmitters observed at many receivers.

    ``links`` is indexed as ``links[receiver_id][tx_id] = channel``. A channel
    can be :class:`LinkChannel` or :class:`TimeVaryingFlatChannel`.
    """

    links: dict[str, dict[str, LinkChannel | TimeVaryingFlatChannel]] = field(default_factory=dict)

    def add_link(self, receiver_id: str, tx_id: str, channel: LinkChannel | TimeVaryingFlatChannel) -> None:
        self.links.setdefault(str(receiver_id), {})[str(tx_id)] = channel

    def propagate(
        self,
        tx_waveforms: Mapping[str, Any],
        *,
        receiver_ids: list[str] | None = None,
        noise_std: float = 0.0,
        seed: int = 0,
        return_contributions: bool = False,
    ) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
        if noise_std < 0 or not np.isfinite(float(noise_std)):
            raise ValueError("noise_std must be finite and non-negative")
        selected = [str(r) for r in receiver_ids] if receiver_ids is not None else list(self.links)
        rng = np.random.default_rng(seed)
        outputs: dict[str, np.ndarray] = {}
        contributions: dict[str, dict[str, np.ndarray]] = {}
        for receiver_id in selected:
            receiver_links = self.links.get(receiver_id, {})
            pieces: dict[str, np.ndarray] = {}
            max_len = 0
            for tx_id, channel in receiver_links.items():
                if tx_id not in tx_waveforms:
                    continue
                piece = channel.propagate(tx_waveforms[tx_id])
                pieces[tx_id] = piece
                max_len = max(max_len, int(piece.size))
            y = np.zeros(max_len, dtype=np.complex64)
            for piece in pieces.values():
                y[:piece.size] += piece
            if noise_std:
                noise = float(noise_std) * (rng.standard_normal(max_len) + 1j * rng.standard_normal(max_len)) / np.sqrt(2.0)
                y = y + noise.astype(np.complex64)
            outputs[receiver_id] = y
            contributions[receiver_id] = pieces
        if return_contributions:
            return outputs, contributions
        return outputs

    receive = propagate


def free_space_path(tx_position_m: Any, rx_position_m: Any, *, sample_rate_hz: float,
                    carrier_frequency_hz: float, path_id: str = "los", min_distance_m: float = 1e-3) -> ChannelPath:
    """Construct a LOS path using free-space amplitude and propagation phase."""
    tx = np.asarray(tx_position_m, dtype=float).reshape(-1)
    rx = np.asarray(rx_position_m, dtype=float).reshape(-1)
    if tx.size != 3 or rx.size != 3:
        raise ValueError("tx_position_m and rx_position_m must each have three coordinates")
    distance = max(float(np.linalg.norm(rx - tx)), float(min_distance_m))
    fs = float(sample_rate_hz)
    fc = float(carrier_frequency_hz)
    if fs <= 0 or fc <= 0:
        raise ValueError("sample_rate_hz and carrier_frequency_hz must be positive")
    delay_seconds = distance / _LIGHT_SPEED_M_S
    delay_samples = int(round(delay_seconds * fs))
    wavelength = _LIGHT_SPEED_M_S / fc
    gain = (wavelength / (4.0 * np.pi * distance)) * np.exp(-1j * 2.0 * np.pi * distance / wavelength)
    return ChannelPath(gain=complex(gain), delay_samples=delay_samples, delay_seconds=delay_seconds,
                       distance_m=distance, path_id=path_id)


def load_time_varying_csi(path: str | Path, *, tx_id: str | None = None, rx_id: str | None = None,
                          sample_rate_hz: float | None = None, key: str | None = None,
                          column: int = 0, normalize: bool = False) -> TimeVaryingFlatChannel:
    """Load a one-link CSI trajectory from ``.npy``, ``.npz`` or ``.mat``."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    fs = sample_rate_hz
    if suffix == ".npy":
        gains = np.load(source, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            selected_key = key or next((k for k in ("csi_one_way", "csi", "gains", "channel", "h") if k in data.files), None)
            if selected_key is None:
                raise ValueError(f"{source} contains no csi/gains/channel/h array")
            gains = data[selected_key]
            if fs is None:
                for fs_key in ("sample_rate_hz", "sample_rate", "Fs"):
                    if fs_key in data.files:
                        fs = float(np.asarray(data[fs_key]).squeeze())
                        break
    elif suffix == ".mat":
        try:
            from scipy.io import loadmat  # type: ignore
        except ImportError as exc:
            raise ImportError("loading MATLAB CSI requires scipy") from exc
        raw = loadmat(source, squeeze_me=True)
        selected_key = key or next((k for k in ("csi_one_way", "csi", "gains", "channel", "h") if k in raw), None)
        if selected_key is None:
            raise ValueError(f"{source} contains no csi/gains/channel/h variable")
        gains = raw[selected_key]
        if fs is None:
            for fs_key in ("sample_rate_hz", "sample_rate", "Fs"):
                if fs_key in raw:
                    fs = float(np.asarray(raw[fs_key]).squeeze())
                    break
    else:
        raise ValueError(f"unsupported CSI format {suffix!r}")
    if fs is None:
        fs = 1.0
    gains = np.asarray(gains).squeeze()
    if gains.ndim == 2:
        if int(column) < 0 or int(column) >= gains.shape[1]:
            raise IndexError(f"column {column} outside CSI shape {gains.shape}")
        gains = gains[:, int(column)]
    if normalize:
        scale = float(np.sqrt(np.mean(np.abs(gains) ** 2)))
        if scale > 0:
            gains = gains / scale
    return TimeVaryingFlatChannel(np.asarray(gains).reshape(-1), sample_rate_hz=float(fs), tx_id=tx_id, rx_id=rx_id)
