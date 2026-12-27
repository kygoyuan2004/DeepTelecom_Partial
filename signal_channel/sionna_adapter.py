"""Adapters for Sionna/SionnaEM pathloss, CSI, CIR and CFR artifacts.

The public DeepTelecom generator currently saves a path-summed
``csi_one_way`` trace. SionnaEM's Step 9 pipeline goes further and exposes
pathloss/CSI and CIR-to-CFR products. This module keeps those products in an
explicit contract before they enter the waveform channel.

The adapter is CPU-only and does not import Sionna at import time. It can read
NPZ/MAT artifacts produced by a GPU run, while a live Sionna backend can call
the conversion functions directly on NumPy arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .channels import ChannelPath, LinkChannel, TimeVaryingFlatChannel, _samples_1d


def cir_to_cfr(
    path_gains: np.ndarray,
    path_delays_s: np.ndarray,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    """Evaluate ``H(f)=sum_l a_l exp(-j 2 pi f tau_l)``.

    ``path_gains`` may be ``[P]`` or ``[T,P]``. The return shape is ``[F]`` or
    ``[T,F]``. This keeps path-level delay information instead of collapsing
    it to one complex scalar.
    """
    gains = np.asarray(path_gains, dtype=np.complex128)
    delays = np.asarray(path_delays_s, dtype=np.float64).reshape(-1)
    freqs = np.asarray(frequencies_hz, dtype=np.float64).reshape(-1)
    if gains.ndim == 1:
        gains = gains[None, :]
        squeeze = True
    elif gains.ndim == 2:
        squeeze = False
    else:
        raise ValueError(f"path_gains must be [P] or [T,P], got {gains.shape}")
    if gains.shape[1] != delays.size:
        raise ValueError(f"path count mismatch gains={gains.shape[1]} delays={delays.size}")
    kernel = np.exp(-2j * np.pi * freqs[:, None] * delays[None, :])
    result = gains @ kernel.T
    return result[0] if squeeze else result


def cir_samples_to_cfr(
    cir: np.ndarray,
    *,
    sampling_rate_hz: float,
    n_fft: int | None = None,
    path_axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert uniformly sampled CIR taps to CFR using an FFT.

    The returned frequency axis follows ``numpy.fft.fftfreq``. ``cir`` can be
    ``[P]`` or ``[T,P]``. For a path-resolved Sionna export use
    :func:`cir_to_cfr` instead when continuous delays are available.
    """
    values = np.asarray(cir, dtype=np.complex128)
    if values.ndim not in (1, 2):
        raise ValueError(f"cir must be [P] or [T,P], got {values.shape}")
    values = np.moveaxis(values, path_axis, -1)
    taps = values.shape[-1]
    n_fft = int(n_fft or taps)
    if n_fft <= 0:
        raise ValueError("n_fft must be positive")
    cfr = np.fft.fft(values, n=n_fft, axis=-1)
    frequencies = np.fft.fftfreq(n_fft, d=1.0 / float(sampling_rate_hz))
    return frequencies.astype(np.float64), cfr.astype(np.complex64)


def pathloss_db_to_gain(pathloss_db: np.ndarray | float, *, phase_rad: np.ndarray | float = 0.0) -> np.ndarray:
    """Convert pathloss in dB to complex voltage gain."""
    loss = np.asarray(pathloss_db, dtype=np.float64)
    phase = np.asarray(phase_rad, dtype=np.float64)
    return (10.0 ** (-loss / 20.0) * np.exp(1j * phase)).astype(np.complex128)


def _select_path_axis(values: np.ndarray, *, rx_index: int = 0, tx_index: int = 0) -> np.ndarray:
    """Select common Sionna leading Rx/Tx axes while preserving time/path."""
    array = np.asarray(values)
    if array.ndim <= 2:
        return array
    # Sionna exports are commonly [Rx, Tx, Path] or [Time, Rx, Tx, Path].
    if array.ndim == 3:
        if rx_index >= array.shape[0] or tx_index >= array.shape[1]:
            raise IndexError(f"rx/tx index outside artifact shape {array.shape}")
        return array[rx_index, tx_index]
    if array.ndim == 4:
        if rx_index >= array.shape[1] or tx_index >= array.shape[2]:
            raise IndexError(f"rx/tx index outside artifact shape {array.shape}")
        return array[:, rx_index, tx_index, :]
    raise ValueError(f"unsupported path artifact shape {array.shape}")


@dataclass
class TimeVaryingMultipathChannel:
    """A time-indexed path-tap channel from Sionna CIR exports."""

    path_gains: np.ndarray
    delay_samples: np.ndarray
    sample_rate_hz: float
    tx_id: str | None = None
    rx_id: str | None = None
    path_delays_s: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        gains = np.asarray(self.path_gains, dtype=np.complex128)
        if gains.ndim == 1:
            gains = gains[None, :]
        if gains.ndim != 2 or gains.shape[1] == 0:
            raise ValueError(f"path_gains must be [T,P] or [P], got {gains.shape}")
        delays = np.asarray(self.delay_samples, dtype=np.int64).reshape(-1)
        if delays.size != gains.shape[1] or np.any(delays < 0):
            raise ValueError("delay_samples must be nonnegative and match path count")
        if float(self.sample_rate_hz) <= 0:
            raise ValueError("sample_rate_hz must be positive")
        self.path_gains = gains
        self.delay_samples = delays
        self.sample_rate_hz = float(self.sample_rate_hz)
        if self.path_delays_s is not None:
            self.path_delays_s = np.asarray(self.path_delays_s, dtype=np.float64).reshape(-1)

    @property
    def max_delay_samples(self) -> int:
        return int(np.max(self.delay_samples))

    def gains_at(self, num_samples: int) -> np.ndarray:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.path_gains.shape[0] == num_samples:
            return self.path_gains
        if self.path_gains.shape[0] == 1:
            return np.repeat(self.path_gains, num_samples, axis=0)
        old = np.linspace(0.0, 1.0, self.path_gains.shape[0])
        new = np.linspace(0.0, 1.0, num_samples)
        out = np.empty((num_samples, self.path_gains.shape[1]), dtype=np.complex128)
        for path_idx in range(self.path_gains.shape[1]):
            out[:, path_idx] = np.interp(new, old, self.path_gains[:, path_idx].real) + 1j * np.interp(
                new, old, self.path_gains[:, path_idx].imag
            )
        return out

    def propagate(self, samples: Any, *, output_length: int | None = None) -> np.ndarray:
        source = _samples_1d(samples).astype(np.complex128)
        length = int(output_length) if output_length is not None else source.size + self.max_delay_samples
        if length <= 0:
            raise ValueError("output_length must be positive")
        count = min(source.size, length)
        gains = self.gains_at(count)
        result = np.zeros(length, dtype=np.complex128)
        for path_idx, delay in enumerate(self.delay_samples):
            end = min(count, length - int(delay))
            if end > 0:
                result[int(delay): int(delay) + end] += source[:end] * gains[:end, path_idx]
        return result.astype(np.complex64)

    apply = propagate

    def cfr(self, frequencies_hz: np.ndarray) -> np.ndarray:
        if self.path_delays_s is None:
            delays = self.delay_samples / float(self.sample_rate_hz)
        else:
            delays = self.path_delays_s
        return cir_to_cfr(self.path_gains, delays, frequencies_hz)


@dataclass
class SionnaChannelArtifact:
    """A normalized pathloss/CIR/CFR artifact and its channel adapter."""

    tx_id: str
    rx_id: str
    sample_rate_hz: float
    path_gains: np.ndarray | None = None
    path_delays_s: np.ndarray | None = None
    pathloss_db: np.ndarray | None = None
    frequencies_hz: np.ndarray | None = None
    cfr: np.ndarray | None = None
    link: LinkChannel | None = None
    time_varying_link: TimeVaryingMultipathChannel | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def channel(self) -> LinkChannel | TimeVaryingMultipathChannel | TimeVaryingFlatChannel:
        if self.time_varying_link is not None:
            return self.time_varying_link
        if self.link is not None:
            return self.link
        raise ValueError("artifact contains no channel representation")


def artifact_from_cir(
    path_gains: np.ndarray,
    path_delays_s: np.ndarray,
    *,
    sample_rate_hz: float,
    tx_id: str,
    rx_id: str,
    pathloss_db: np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> SionnaChannelArtifact:
    gains = np.asarray(path_gains, dtype=np.complex128)
    delays = np.asarray(path_delays_s, dtype=np.float64).reshape(-1)
    if gains.ndim == 1:
        delay_samples = np.rint(delays * float(sample_rate_hz)).astype(np.int64)
        link = LinkChannel(
            paths=[ChannelPath(gain=complex(g), delay_samples=int(d), delay_seconds=float(t), path_id=f"path-{idx}")
                   for idx, (g, d, t) in enumerate(zip(gains, delay_samples, delays))],
            sample_rate_hz=float(sample_rate_hz), tx_id=tx_id, rx_id=rx_id,
        )
        return SionnaChannelArtifact(tx_id, rx_id, float(sample_rate_hz), gains, delays, pathloss_db, link=link,
                                     metadata=dict(metadata or {}))
    if gains.ndim == 2:
        delay_samples = np.rint(delays * float(sample_rate_hz)).astype(np.int64)
        tv = TimeVaryingMultipathChannel(gains, delay_samples, float(sample_rate_hz), tx_id, rx_id, delays,
                                         dict(metadata or {}))
        return SionnaChannelArtifact(tx_id, rx_id, float(sample_rate_hz), gains, delays, pathloss_db,
                                     time_varying_link=tv, metadata=dict(metadata or {}))
    raise ValueError(f"path_gains must be [P] or [T,P], got {gains.shape}")


def artifact_from_csi(
    coefficients: np.ndarray,
    *,
    sample_rate_hz: float,
    tx_id: str,
    rx_id: str,
    metadata: Mapping[str, Any] | None = None,
) -> SionnaChannelArtifact:
    coeff = np.asarray(coefficients, dtype=np.complex128).reshape(-1)
    flat = TimeVaryingFlatChannel(coeff, float(sample_rate_hz), tx_id, rx_id)
    return SionnaChannelArtifact(tx_id, rx_id, float(sample_rate_hz), path_gains=coeff,
                                 time_varying_link=flat, metadata=dict(metadata or {}))


def load_sionna_artifact(
    path: str | Path,
    *,
    tx_id: str,
    rx_id: str,
    sample_rate_hz: float | None = None,
    rx_index: int = 0,
    tx_index: int = 0,
    path_gain_key: str | None = None,
    delay_key: str | None = None,
    pathloss_key: str | None = None,
    frequency_key: str | None = None,
) -> SionnaChannelArtifact:
    """Load a SionnaEM/DeepTelecom NPZ or MAT export.

    Key names are detected from common SionnaEM and DeepTelecom conventions,
    while explicit key arguments take precedence.
    """
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    if suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
    elif suffix == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:  # pragma: no cover
            raise ImportError("MAT artifacts require scipy") from exc
        payload = {key: value for key, value in loadmat(source, squeeze_me=True).items() if not key.startswith("__")}
    else:
        raise ValueError("Sionna artifacts must be NPZ or MAT")

    def choose(explicit: str | None, names: tuple[str, ...]) -> Any | None:
        if explicit:
            if explicit not in payload:
                raise KeyError(f"{explicit!r} missing from {source}")
            return payload[explicit]
        for name in names:
            if name in payload:
                return payload[name]
        return None

    fs = sample_rate_hz
    if fs is None:
        raw_fs = choose(None, ("sample_rate_hz", "sample_rate", "Fs", "fs", "rt_cir_sampling_frequency_hz"))
        if raw_fs is not None:
            fs = float(np.asarray(raw_fs).squeeze())
    if fs is None or fs <= 0:
        raise ValueError("sample_rate_hz is required for Sionna artifact")
    gains_raw = choose(path_gain_key, ("path_gains", "path_coefficients", "cir_coefficients", "a", "gains"))
    delays_raw = choose(delay_key, ("path_delays_s", "path_delays", "delays_s", "tau", "delays"))
    pathloss_raw = choose(pathloss_key, ("pathloss_db", "path_loss_db", "pathloss", "path_loss"))
    freq_raw = choose(frequency_key, ("frequencies_hz", "frequency_hz", "freq_axis_hz", "frequencies"))
    metadata: dict[str, Any] = {"source_path": str(source), "rx_index": int(rx_index), "tx_index": int(tx_index)}
    if gains_raw is not None and delays_raw is not None:
        gains = _select_path_axis(np.asarray(gains_raw), rx_index=rx_index, tx_index=tx_index)
        delays = np.asarray(delays_raw, dtype=np.float64).reshape(-1)
        pathloss = None if pathloss_raw is None else _select_path_axis(np.asarray(pathloss_raw), rx_index=rx_index, tx_index=tx_index)
        artifact = artifact_from_cir(gains, delays, sample_rate_hz=float(fs), tx_id=tx_id, rx_id=rx_id,
                                     pathloss_db=pathloss, metadata=metadata)
        if freq_raw is not None:
            artifact.frequencies_hz = np.asarray(freq_raw, dtype=np.float64).reshape(-1)
            artifact.cfr = cir_to_cfr(gains, delays, artifact.frequencies_hz)
        return artifact
    csi_raw = choose(None, ("csi", "csi_one_way", "channel", "h"))
    if csi_raw is None:
        raise ValueError(f"No path gains/delays or CSI found in {source}")
    coeff = _select_path_axis(np.asarray(csi_raw), rx_index=rx_index, tx_index=tx_index).reshape(-1)
    artifact = artifact_from_csi(coeff, sample_rate_hz=float(fs), tx_id=tx_id, rx_id=rx_id, metadata=metadata)
    return artifact


def _extract_sionna_link_array(values: Any, *, rx_index: int, tx_index: int) -> np.ndarray:
    """Extract one Rx/Tx path vector from common ``Paths.cir`` layouts."""
    array = np.asarray(values)
    if array.ndim == 6:
        # Sionna RT CIR commonly uses [Rx, RxAnt, Tx, TxAnt, Path, Time].
        return np.asarray(array[rx_index, 0, tx_index, 0, :, 0]).reshape(-1)
    if array.ndim == 5:
        return np.asarray(array[rx_index, 0, 0, :, 0]).reshape(-1)
    if array.ndim == 4:
        return np.asarray(array[rx_index, tx_index, 0, :]).reshape(-1)
    if array.ndim in (1, 2):
        return _select_path_axis(array, rx_index=rx_index, tx_index=tx_index).reshape(-1)
    raise ValueError(f"unsupported Sionna CIR layout {array.shape}")


def solve_sionna_link(
    scene: Any,
    *,
    tx_id: str,
    rx_id: str,
    sample_rate_hz: float,
    carrier_frequency_hz: float | None = None,
    rx_index: int = 0,
    tx_index: int = 0,
    max_depth: int = 2,
    los: bool = True,
    specular_reflection: bool = True,
    diffuse_reflection: bool = False,
    diffraction: bool = False,
    edge_diffraction: bool = False,
    refraction: bool = False,
    synthetic_array: bool = False,
) -> SionnaChannelArtifact:
    """Run a live Sionna RT ``PathSolver`` and return a normalized artifact.

    Sionna is imported lazily, so CPU-only users can still import and test the
    rest of the package. This follows the same ``PathSolver(...).cir()`` call
    used by the existing DeepTelecom generator and preserves the path delays
    instead of summing them into ``csi_one_way``.
    """
    try:
        from sionna.rt import PathSolver
    except ImportError as exc:  # pragma: no cover - depends on GPU environment
        raise ImportError("solve_sionna_link requires the Sionna RT environment") from exc
    if carrier_frequency_hz is not None:
        try:
            scene.frequency = float(carrier_frequency_hz)
        except Exception:
            pass
    solver = PathSolver()
    paths = solver(
        scene,
        max_depth=int(max_depth),
        los=bool(los),
        specular_reflection=bool(specular_reflection),
        diffuse_reflection=bool(diffuse_reflection),
        diffraction=bool(diffraction),
        edge_diffraction=bool(edge_diffraction),
        refraction=bool(refraction),
        synthetic_array=bool(synthetic_array),
    )
    coefficients, delays = paths.cir(
        sampling_frequency=float(sample_rate_hz),
        normalize_delays=False,
        out_type="numpy",
    )
    gains = _extract_sionna_link_array(coefficients, rx_index=rx_index, tx_index=tx_index)
    tau = _extract_sionna_link_array(delays, rx_index=rx_index, tx_index=tx_index).astype(np.float64)
    valid = np.isfinite(tau) & np.isfinite(gains.real) & np.isfinite(gains.imag) & (np.abs(gains) > 0)
    gains = gains[valid]
    tau = tau[valid]
    if gains.size == 0:
        raise ValueError("Sionna PathSolver returned no valid paths for the selected link")
    metadata = {"backend": "sionna.rt.PathSolver", "max_depth": int(max_depth),
                "rx_index": int(rx_index), "tx_index": int(tx_index),
                "path_count": int(gains.size)}
    artifact = artifact_from_cir(gains, tau, sample_rate_hz=float(sample_rate_hz), tx_id=tx_id, rx_id=rx_id,
                                 metadata=metadata)
    artifact.frequencies_hz = np.fft.fftfreq(1024, d=1.0 / float(sample_rate_hz))
    artifact.cfr = cir_to_cfr(gains, tau, artifact.frequencies_hz)
    return artifact


def save_sionna_artifact(path: str | Path, artifact: SionnaChannelArtifact) -> Path:
    """Persist normalized path-level coefficients, delays and CFR for replay."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "tx_id": np.asarray(artifact.tx_id),
        "rx_id": np.asarray(artifact.rx_id),
        "sample_rate_hz": np.asarray(artifact.sample_rate_hz),
        "metadata_json": np.asarray(json.dumps(artifact.metadata, ensure_ascii=False, default=str)),
    }
    if artifact.path_gains is not None:
        payload["path_gains"] = np.asarray(artifact.path_gains)
    if artifact.path_delays_s is not None:
        payload["path_delays_s"] = np.asarray(artifact.path_delays_s)
    if artifact.pathloss_db is not None:
        payload["pathloss_db"] = np.asarray(artifact.pathloss_db)
    if artifact.frequencies_hz is not None:
        payload["frequencies_hz"] = np.asarray(artifact.frequencies_hz)
    if artifact.cfr is not None:
        payload["cfr"] = np.asarray(artifact.cfr)
    np.savez_compressed(target, **payload)
    return target
