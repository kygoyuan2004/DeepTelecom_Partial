#!/usr/bin/env python3
"""Run real Sionna RT paths with two independent RFGPT MATLAB waveforms.

The script uses the local Sionna RT 2.1.0 environment when it is available,
extracts path-level CIR for two base stations and two receiver points, then
hands those artifacts to ``signal_channel`` for waveform propagation and
pilot/code recovery. It is deliberately separate from the deterministic
artifact replay script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WEATHER_ROOT = ROOT / "generator" / "src"
if WEATHER_ROOT.is_dir() and str(WEATHER_ROOT) not in sys.path:
    sys.path.insert(0, str(WEATHER_ROOT))

DEFAULT_WAVEFORM_A = ROOT / "scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000001.mat"
DEFAULT_WAVEFORM_B = ROOT / "scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000002.mat"
# Prefer the gateway repository checked into the same DeepTelecom workspace.
# Keep the historical absolute location as a fallback for older checkouts.
_WORKSPACE_ROOT = Path(os.environ.get("DEEPTELECOM_WORKSPACE_ROOT", ROOT.parents[1]))
_LOCAL_GATEWAY_ROOT = _WORKSPACE_ROOT / "deeptelecom_zijingang_rf_gateway"
_GATEWAY_ENV = os.environ.get("DEEPTELECOM_GATEWAY_ROOT")
_LEGACY_GATEWAY_ROOT = Path(_GATEWAY_ENV).expanduser() if _GATEWAY_ENV else Path("/__deeptelecom_gateway_not_configured__")
GATEWAY_ROOT = _LOCAL_GATEWAY_ROOT if _LOCAL_GATEWAY_ROOT.is_dir() else _LEGACY_GATEWAY_ROOT
DEFAULT_LOCAL_SCENE = GATEWAY_ROOT / "deeptelecom/sionna_runs/rt_s9sm9f47/scene.xml"


def _configure_local_sionna_runtime() -> None:
    """Make the checked-in LLVM/zstd runtime discoverable on this Mac."""
    llvm = GATEWAY_ROOT / "tools/llvm18/llvm@18/18.1.8/lib/libLLVM.dylib"
    zstd = GATEWAY_ROOT / "tools/llvm18/zstd/1.6.0/lib"
    llvm_dir = llvm.parent
    if llvm.is_file():
        os.environ.setdefault("DRJIT_LIBLLVM_PATH", str(llvm))
        old = os.environ.get("DYLD_LIBRARY_PATH", "")
        pieces = [str(zstd), str(llvm_dir)] + ([old] if old else [])
        os.environ["DYLD_LIBRARY_PATH"] = os.pathsep.join(pieces)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/deeptelecom_mpl")


def _reexec_with_local_sionna_runtime() -> None:
    """Set loader variables before Python imports Dr.Jit on macOS."""
    llvm = GATEWAY_ROOT / "tools/llvm18/llvm@18/18.1.8/lib/libLLVM.dylib"
    zstd = GATEWAY_ROOT / "tools/llvm18/zstd/1.6.0/lib"
    if not llvm.is_file() or os.environ.get("DEEPTELECOM_SIONNA_ENV_READY") == "1":
        return
    env = os.environ.copy()
    env["DRJIT_LIBLLVM_PATH"] = str(llvm)
    old = env.get("DYLD_LIBRARY_PATH", "")
    env["DYLD_LIBRARY_PATH"] = os.pathsep.join([str(zstd), str(llvm.parent)] + ([old] if old else []))
    env["MPLCONFIGDIR"] = env.get("MPLCONFIGDIR", "/tmp/deeptelecom_mpl")
    env["DEEPTELECOM_SIONNA_ENV_READY"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def _load_sionna():
    _configure_local_sionna_runtime()
    try:
        import mitsuba as mi
        # Set the backend before importing Sionna so its custom plugins are
        # registered against the same variant that PathSolver will use.
        mi.set_variant("llvm_ad_mono_polarized")
        import sionna.rt as rt
        if mi.variant() != "llvm_ad_mono_polarized":
            raise RuntimeError(f"unexpected Mitsuba variant {mi.variant()!r}")
        from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "Sionna RT import failed. Check the gateway venv and LLVM/zstd runtime "
            f"under {GATEWAY_ROOT}"
        ) from exc
    return mi, rt, PathSolver, PlanarArray, Receiver, Transmitter, load_scene


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.complex64).reshape(-1)
    rms = float(np.sqrt(np.mean(np.abs(values) ** 2)))
    if rms <= 0 or not np.isfinite(rms):
        raise ValueError("waveform RMS is zero or invalid")
    return (values / rms).astype(np.complex64)


def _nmse(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref = np.asarray(reference).reshape(-1)
    est = np.asarray(estimate).reshape(-1)
    count = min(ref.size, est.size)
    error = ref[:count] - est[:count]
    return float(np.mean(np.abs(error) ** 2) / max(np.mean(np.abs(ref[:count]) ** 2), 1e-15))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_waveform_samples(waveform) -> str:
    """Hash canonical IQ samples and sample rate, excluding MAT timestamps."""
    digest = hashlib.sha256()
    digest.update(np.asarray(waveform.sample_rate_hz, dtype="<f8").tobytes())
    digest.update(np.asarray(waveform.as_1d(), dtype="<c8").tobytes())
    return digest.hexdigest()


def _solve_scene(sample_rate_hz: float, *, max_depth: int = 1, seed: int = 41,
                 scene_source: Path | None = None, scene_profile: str = "munich",
                 weather_config: Path | None = None):
    from signal_channel import artifact_from_cir, cir_to_cfr, pathloss_db_to_gain

    mi, rt, PathSolver, PlanarArray, Receiver, Transmitter, load_scene = _load_sionna()
    resolved_scene = rt.scene.munich if scene_source is None else str(scene_source)
    scene = load_scene(resolved_scene, merge_shapes=True)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern="dipole", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern="dipole", polarization="V")
    if scene_profile == "bridge":
        tx_positions = [[0.0, 0.0, 0.0], [0.0, 20.0, 0.0]]
        rx_positions = [[100.0, 0.0, 0.0], [100.0, 20.0, 0.0]]
    elif scene_profile == "persistent":
        tx_positions = [[0.0, 0.0, 10.0], [72.0, -18.0, 15.0]]
        rx_positions = [[40.0, 0.0, 1.5], [52.0, -8.0, 1.5]]
    else:
        tx_positions = [[8.5, 21.0, 27.0], [20.0, 50.0, 20.0]]
        rx_positions = [[45.0, 90.0, 1.5], [30.0, 70.0, 1.5]]
    tx_ids = ["bs-001", "bs-002"]
    rx_ids = ["point-001", "point-002"]
    for tx_id, position in zip(tx_ids, tx_positions):
        scene.add(Transmitter(name=tx_id, position=position))
    for rx_id, position in zip(rx_ids, rx_positions):
        scene.add(Receiver(name=rx_id, position=position))
    for tx_id, rx_id in zip(tx_ids, rx_ids):
        scene.get(tx_id).look_at(scene.get(rx_id))
    start = time.perf_counter()
    paths = PathSolver(deterministic=True)(
        scene=scene,
        max_depth=int(max_depth),
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
        synthetic_array=True,
        seed=int(seed),
    )
    coefficients, delays = paths.cir(normalize_delays=False, out_type="numpy")
    elapsed = time.perf_counter() - start
    weather_run = None
    weather_metadata = None
    if weather_config is not None:
        from weather.generation import WeatherRun
        weather_run = WeatherRun.read(
            weather_config,
            {"carrier_frequency_hz": float(scene.frequency[0]), "rt_refraction": False},
        )
        if weather_run is not None and weather_run.weather.enabled:
            from weather.sionna_adapter import extract_cir
            weather_cir = extract_cir(paths, scene, sampling_frequency=sample_rate_hz)
            weather_channel = weather_cir.apply(weather_run.weather, outdoor=weather_run.outdoor)
            coefficients = np.asarray(weather_channel.a)
            delays = np.asarray(weather_channel.tau)
            weather_metadata = json.loads(weather_run.metadata())
    artifacts = {}
    frequencies_hz = np.fft.fftshift(np.fft.fftfreq(512, d=1.0 / sample_rate_hz))
    for rx_index, rx_id in enumerate(rx_ids):
        for tx_index, tx_id in enumerate(tx_ids):
            gains = np.asarray(coefficients[rx_index, 0, tx_index, 0, :, 0], dtype=np.complex128)
            delays_s = np.asarray(delays[rx_index, tx_index, :], dtype=np.float64)
            valid = np.isfinite(delays_s) & (delays_s >= 0) & np.isfinite(gains.real) & np.isfinite(gains.imag)
            valid &= np.abs(gains) > 0
            gains, delays_s = gains[valid], delays_s[valid]
            if gains.size == 0:
                raise RuntimeError(f"Sionna returned no valid paths for {rx_id}/{tx_id}")
            pathloss_db = -20.0 * np.log10(np.maximum(np.abs(gains), 1e-15))
            artifact = artifact_from_cir(
                gains, delays_s, sample_rate_hz=sample_rate_hz, tx_id=tx_id, rx_id=rx_id,
                pathloss_db=pathloss_db,
                metadata={"backend": "sionna.rt.PathSolver", "scene": scene_profile,
                          "max_depth": int(max_depth), "solver_seed": int(seed),
                          "path_count": int(gains.size),
                          "weather": weather_metadata},
            )
            artifact.frequencies_hz = frequencies_hz
            artifact.cfr = cir_to_cfr(gains, delays_s, frequencies_hz)
            artifacts[f"{rx_id}/{tx_id}"] = artifact
    return artifacts, {"elapsed_s": elapsed, "solver_variant": mi.variant(),
                       "scene_source": str(resolved_scene), "scene_profile": scene_profile, "frequency_hz": 3.5e9,
                       "path_shapes": {"coefficients": list(coefficients.shape), "delays": list(delays.shape)},
                       "weather": weather_metadata}


def run(waveform_a: Path, waveform_b: Path, output_dir: Path, num_samples: int = 2048,
        pilot_length: int = 128, noise_std: float = 1e-7, max_depth: int = 1,
        scene_source: Path | None = None, scene_profile: str = "munich",
        weather_config: Path | None = None) -> dict:
    from signal_channel import (MultiBaseStationScene, build_training_frames, load_rfgpt_waveform,
                                orthogonal_pilots, save_sionna_artifact, separate_and_recover)

    output_dir.mkdir(parents=True, exist_ok=True)
    wa = load_rfgpt_waveform(waveform_a, tx_id="bs-001", technology="LTE-UL")
    wb = load_rfgpt_waveform(waveform_b, tx_id="bs-002", technology="LTE-UL")
    if wa.sample_rate_hz != wb.sample_rate_hz:
        raise ValueError(f"RFGPT sample rates differ: {wa.sample_rate_hz} vs {wb.sample_rate_hz}")
    fs = float(wa.sample_rate_hz)
    if wa.num_samples < num_samples or wb.num_samples < num_samples:
        raise ValueError("both independent RFGPT waveforms must contain num_samples")
    payloads = {"bs-001": _normalize(wa.as_1d()[:num_samples]),
                "bs-002": _normalize(wb.as_1d()[:num_samples])}
    artifacts, solver_info = _solve_scene(fs, max_depth=max_depth, scene_source=scene_source,
                                          scene_profile=scene_profile, weather_config=weather_config)
    scene = MultiBaseStationScene()
    artifact_meta = {}
    max_delay = 0
    for key, artifact in artifacts.items():
        path = output_dir / "artifacts" / (key.replace("/", "__") + ".npz")
        save_sionna_artifact(path, artifact)
        rx_id, tx_id = key.split("/")
        scene.add_link(rx_id, tx_id, artifact.channel())
        max_delay = max(max_delay, artifact.channel().max_delay_samples)
        artifact_meta[key] = {"path": str(path), "path_count": int(artifact.path_gains.size),
                              "max_delay_samples": int(artifact.channel().max_delay_samples),
                              "cfr_shape": list(artifact.cfr.shape),
                              "pathloss_db": np.asarray(artifact.pathloss_db).tolist()}
    # Keep the guard interval longer than the largest physical path delay so
    # the receiver does not mix the end of one coded payload block into the
    # next block when a scene contains long reflected paths.
    guard_samples = max(8, int(max_delay) + 4)
    pilots = orthogonal_pilots(2, pilot_length, seed=91)
    frames, layout = build_training_frames(payloads, pilots, guard_samples=guard_samples)
    received, contributions = scene.propagate(frames, noise_std=noise_std, seed=20261227, return_contributions=True)
    metrics = {}
    for rx_id, rx_iq in received.items():
        result = separate_and_recover(rx_iq, frames, pilots, layout=layout, max_delay_samples=max_delay)
        source_metrics = {}
        for tx_id in payloads:
            nmse = _nmse(payloads[tx_id], result["recovered_payloads"][tx_id])
            source_metrics[tx_id] = {"nmse": nmse, "evm_rms": float(np.sqrt(nmse))}
        metrics[rx_id] = {"pilot_fit_relative_residual": float(result["pilot_fit_relative_residual"]),
                          "mean_block_fit_relative_residual": float(result["mean_block_fit_relative_residual"]),
                          "sources": source_metrics}
        save = {"rx_iq": rx_iq}
        for tx_id in payloads:
            save[f"contribution__{tx_id}"] = contributions[rx_id][tx_id]
            save[f"recovered__{tx_id}"] = result["recovered_payloads"][tx_id]
            save[f"truth__{tx_id}"] = payloads[tx_id]
        np.savez_compressed(output_dir / f"{rx_id}.npz", **save)
    manifest = {"schema_version": "deeptelecom-signal-channel-v0", "experiment": "real_sionna_rt_rfgpt_e2e",
                "waveforms": {"bs-001": {"path": str(waveform_a), "sha256": _sha256_file(waveform_a),
                                           "sha256_samples": _sha256_waveform_samples(wa)},
                              "bs-002": {"path": str(waveform_b), "sha256": _sha256_file(waveform_b),
                                           "sha256_samples": _sha256_waveform_samples(wb)},
                              "independent_mat_files": True, "sample_rate_hz": fs,
                              "payload_samples": int(num_samples)},
                "sionna": solver_info, "propagation": {"backend": "sionna.rt.PathSolver",
                "pathloss_db": True, "path_resolved_cir": True, "cir_to_cfr": True,
                "live_sionna_rt": True, "max_depth": int(max_depth),
                "weather_attenuation": bool(solver_info.get("weather"))},
                "scene": {"transmitters": list(payloads), "receivers": list(received)},
                "receiver": {"pilot_length": int(pilot_length), "guard_samples": int(guard_samples),
                             "max_delay_samples": int(max_delay), "noise_std": float(noise_std)},
                "artifacts": artifact_meta, "metrics": metrics}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    _reexec_with_local_sionna_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-a", type=Path, default=DEFAULT_WAVEFORM_A)
    parser.add_argument("--waveform-b", type=Path, default=DEFAULT_WAVEFORM_B)
    parser.add_argument("--output", type=Path, default=Path("/tmp/deeptelecom_real_sionna_rfgpt_e2e"))
    parser.add_argument("--num-samples", type=int, default=2048)
    parser.add_argument("--pilot-length", type=int, default=256 if DEFAULT_LOCAL_SCENE.is_file() else 128)
    parser.add_argument("--noise-std", type=float, default=1e-7)
    parser.add_argument("--max-depth", type=int, default=2 if DEFAULT_LOCAL_SCENE.is_file() else 1)
    parser.add_argument("--scene-source", type=Path,
                        default=DEFAULT_LOCAL_SCENE if DEFAULT_LOCAL_SCENE.is_file() else None,
                        help="Sionna XML scene. Omit to use sionna.rt.scene.munich.")
    parser.add_argument("--scene-profile", choices=("munich", "bridge", "persistent"),
                        default="bridge" if DEFAULT_LOCAL_SCENE.is_file() else "munich")
    parser.add_argument("--weather-config", type=Path,
                        help="Optional ITU-R weather JSON from generator/config")
    args = parser.parse_args()
    manifest = run(args.waveform_a.expanduser().resolve(), args.waveform_b.expanduser().resolve(),
                   args.output.expanduser().resolve(), args.num_samples, args.pilot_length,
                   args.noise_std, args.max_depth,
                   None if args.scene_source is None else args.scene_source.expanduser().resolve(),
                   args.scene_profile,
                   None if args.weather_config is None else args.weather_config.expanduser().resolve())
    print(json.dumps(manifest["metrics"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
