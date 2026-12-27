# Adapted and formatted for DeepTelecom Platform from Partial 9fee67c (Apache-2.0).
"""Absolute-delay, per-ray NumPy adapter for Sionna RT 2.x.

No path tracing dependency at import time. Deliberately outside the AD graph.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .config import WeatherConfig
from .model import Attenuation, path_attenuation_db

C = 299792458.0


@lru_cache(maxsize=1)
def cpu_runtime():
    """CPU examples use the system LLVM or an explicit DRJIT_LIBLLVM_PATH."""
    import os
    from pathlib import Path

    if os.name == "nt":
        import atexit
        import ctypes
        import gc

        path = os.environ.get("DRJIT_LIBLLVM_PATH")
        # Keep LLVM loaded until all Windows JIT kernels have been released.
        llvm = ctypes.WinDLL(path) if path and Path(path).is_absolute() else None
    import mitsuba as mi

    mi.set_variant("llvm_ad_mono_polarized")
    import drjit as dr
    from sionna import rt

    dr.set_thread_count(1)
    if os.name == "nt":

        @atexit.register
        def release_kernels(_llvm=llvm):
            dr.sync_thread()
            gc.collect()
            dr.flush_malloc_cache()
            dr.flush_kernel_cache()

    return rt


def _expand(x, a):
    """Synthetic [rx,tx,path] or explicit [rx,ra,tx,ta,path] -> CIR with time."""
    # RT 2.0.1 omits polarization axes from explicit-array delays on empty links.
    if x.ndim == 5 and x.shape[-1] == 0 and a.ndim == 6:
        x = x.reshape(a.shape[:-1])
    if x.ndim == 3 and a.ndim in (5, 6):
        x = x[:, None, :, None, :]
    return x[..., None] if a.ndim == x.ndim + 1 else x


def attenuate(a, loss_db):
    loss = np.asarray(loss_db, dtype=float)
    if not np.all(np.isfinite(loss) & (loss >= 0)):
        raise ValueError("Loss must be finite and non-negative")
    return (a * _expand(10.0 ** (-loss / 20.0), a)).astype(a.dtype)


@dataclass(frozen=True)
class Channel:
    a: np.ndarray
    tau: np.ndarray
    loss: Attenuation
    valid: np.ndarray | None = None

    def cfr(self, offsets_hz):
        """Subcarrier offsets, not absolute RF frequencies. Time precedes frequency."""
        offsets = np.atleast_1d(np.asarray(offsets_hz, float))
        ok = np.isfinite(self.tau) & (self.tau >= 0)
        if self.valid is not None:
            ok &= self.valid
        t = np.where(ok, self.tau, 0.0).astype(float)
        # Keep the raw CIR intact when weather is off, but never sum padded paths.
        a = np.where(_expand(ok, self.a), self.a, 0.0)
        if a.ndim == t.ndim or (t.ndim, a.ndim) == (3, 5):
            a = a[..., None]
        phase = np.exp(-2j * np.pi * _expand(t, a)[..., None] * offsets)
        return np.sum(a[..., None] * phase, axis=-3)


@dataclass(frozen=True)
class RayBundle:
    a: np.ndarray
    tau: np.ndarray
    frequency_hz: float
    valid: np.ndarray
    lengths_m: np.ndarray
    elevations_deg: np.ndarray
    penetrates: bool = False

    def apply(self, config=None, *, outdoor=False, exposure=None, cache=True):
        """Supply (gas,rain,fog) segment fractions or explicitly assume outdoor paths."""
        if config is None or not config.enabled:
            zero = np.zeros(self.tau.shape, float)
            return Channel(self.a, self.tau, Attenuation(zero, zero, zero), self.valid)
        if exposure is None:
            if not outdoor or self.penetrates:
                raise ValueError(
                    "Confirm outdoor=True or supply explicit segment exposure for mixed paths"
                )
        else:
            exposure = tuple(np.broadcast_to(x, self.lengths_m.shape) for x in exposure)
        segments = path_attenuation_db(
            self.frequency_hz,
            self.lengths_m,
            config,
            elevation_deg=self.elevations_deg,
            exposure=exposure,
            cache=cache,
        )
        if segments.gas.shape != self.lengths_m.shape:
            raise ValueError("Supply one weather scenario per CIR or match the segment shape")
        loss = Attenuation(*(part.sum(-1) for part in segments))
        a = attenuate(self.a, loss.total)
        return Channel(np.where(_expand(self.valid, a), a, 0.0), self.tau, loss, self.valid)


def _endpoints(positions, n_devices, n_ports):
    # Patterns precede physical element indices in Paths._fuse_pattern_array_dims.
    coords = np.asarray(positions.numpy(), float).T.reshape(n_devices, -1, 3)
    if n_ports % coords.shape[1]:
        raise ValueError("Array size does not match source/target layout")
    return np.tile(coords, (1, n_ports // coords.shape[1], 1))


def extract_cir(paths, scene, *, sampling_frequency=1.0, num_time_steps=1):
    """Freeze the absolute-delay CIR and segmented geometry once per RT solve."""
    a, tau = paths.cir(
        normalize_delays=False,
        out_type="numpy",
        sampling_frequency=sampling_frequency,
        num_time_steps=num_time_steps,
    )
    f = float(scene.frequency[0])
    # RT 2.0.1 and 2.2.1 snapshot the carrier on Paths without a public getter.
    if hasattr(paths, "_frequency") and float(paths._frequency[0]) != f:
        raise ValueError("Scene frequency changed after solving paths")
    ok = np.isfinite(tau) & (tau >= 0) & paths.valid.numpy().astype(bool)
    if tau.size == 0:
        empty = np.zeros(tau.shape + (paths.interactions.shape[0] + 1,))
        return RayBundle(a, tau, f, ok, empty, empty)
    if paths.synthetic_array:
        nr, nt, _ = tau.shape
        tx = _endpoints(paths.sources, nt, 1)[None, :, :, :]
        rx = _endpoints(paths.targets, nr, 1)[:, None, :, :]
    else:
        nr, ra, nt, ta, _ = tau.shape
        tx = _endpoints(paths.sources, nt, ta)[None, None, :, :, None, :]
        rx = _endpoints(paths.targets, nr, ra)[:, :, None, None, None, :]
    kinds = paths.interactions.numpy()
    current = np.broadcast_to(tx, tau.shape + (3,))
    segments = []
    for kind, vertex in zip(kinds, paths.vertices.numpy(), strict=False):
        # NONE marks trailing padding. Finish the ray at the first such slot,
        # then repeat the receiver so only trailing segments have zero length.
        point = np.where((ok & (kind != 0))[..., None], vertex, rx)
        segments.append(point - current)
        current = point
    segments.append(rx - current)
    delta = np.where(ok[..., None, None], np.stack(segments, axis=-2), 0.0)
    lengths = np.linalg.norm(delta, axis=-1)
    elevations = np.rad2deg(np.arctan2(delta[..., 2], np.hypot(delta[..., 0], delta[..., 1])))
    return RayBundle(a, tau, f, ok, lengths, elevations, bool(np.any((kinds == 4) & ok)))


def apply_weather_to_cir(
    a,
    absolute_tau_s,
    frequency_hz,
    config: WeatherConfig,
    *,
    valid=None,
    outdoor=False,
    exposure=None,
):
    """Fallback for geometric delays only. Requires fixed elevation for rain.

    Arrays follow Paths.cir or [..., paths, time]. Padded coefficients are zeroed
    when enabled. The original time array, including its sentinels, is preserved.
    """
    t = np.asarray(absolute_tau_s)
    a = np.asarray(a)
    if not np.iscomplexobj(a) or t.ndim == 0:
        raise ValueError("Expected complex coefficients and at least a path axis")
    if t.ndim == 3 and a.ndim in (5, 6):
        matched = (a.shape[0], a.shape[2], a.shape[4]) == t.shape
    else:
        matched = a.shape == t.shape or a.shape[:-1] == t.shape
    if not matched:
        raise ValueError("Coefficient and absolute delay dimensions disagree")
    ok = np.isfinite(t) & (t >= 0)
    if valid is not None:
        ok &= np.asarray(valid, bool)
    if (
        config.enabled
        and config.rain_enabled
        and np.any(np.asarray(config.rain_rate_mm_h) > 0)
        and config.elevation_mode != "fixed"
    ):
        raise ValueError("Delay-only rain calculation requires elevation_mode='fixed'")
    lengths = np.where(ok, t.astype(float) * C, 0.0)[..., None]
    if exposure is not None:
        exposure = tuple(np.broadcast_to(x, t.shape)[..., None] for x in exposure)
    return RayBundle(a, t, frequency_hz, ok, lengths, np.zeros_like(lengths)).apply(
        config, outdoor=outdoor, exposure=exposure
    )
