#!/usr/bin/env python3
"""Run a GPU-gated persistent physical-task experiment.

The runner refuses to label a CPU fallback as a GPU result.  On a host without
an NVIDIA device it writes a complete preflight receipt and exits with status
2.  On a supported host it runs a small Sionna RT CUDA CIR smoke together with
the extended physical-task set on every cycle.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from deeptelecom.bundle import hash_file
from deeptelecom.physical_task import run_persistent_physical_experiment, verify_persistent_physical_run


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def _append(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def gpu_preflight() -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_id": "deeptelecom-gpu-preflight-v1",
        "utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nvidia_smi": {"available": False},
        "mitsuba": {"available": False, "cuda_variant": False},
        "torch": {"available": False, "cuda_available": False},
    }
    executable = shutil.which("nvidia-smi")
    if executable:
        completed = subprocess.run(
            [executable, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        result["nvidia_smi"] = {
            "available": completed.returncode == 0,
            "path": executable,
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    try:
        import mitsuba as mi

        variants = list(mi.variants())
        result["mitsuba"] = {
            "available": True,
            "variants": variants,
            "cuda_variant": "cuda_ad_mono_polarized" in variants,
        }
    except Exception as exc:
        result["mitsuba"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        import torch

        result["torch"] = {
            "available": True,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()),
        }
    except Exception as exc:
        result["torch"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    result["gpu_available"] = bool(
        result["nvidia_smi"].get("available")
        and result["mitsuba"].get("cuda_variant")
    )
    result["decision"] = "run" if result["gpu_available"] else "blocked"
    return result


def _gpu_cir_smoke(scene_xml: Path, out: Path, cycle: int, samples: int) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        import mitsuba as mi

        mi.set_variant("cuda_ad_mono_polarized")
        import sionna.rt as rt

        scene = rt.load_scene(str(scene_xml))
        scene.frequency = 5e9
        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        tx = rt.Transmitter("tx", [2.0, 2.0, 2.5], power_dbm=20.0)
        rx = rt.Receiver("rx", [6.0, 2.0, 1.5])
        scene.add(tx)
        scene.add(rx)
        tx.look_at(rx)
        paths = rt.PathSolver()(
            scene,
            max_depth=2,
            max_num_paths_per_src=max(1000, samples),
            samples_per_src=samples,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=True,
            diffraction=False,
            seed=42 + cycle,
        )
        gains, delays = paths.cir(out_type="numpy")
        record = {
            "schema_id": "deeptelecom-gpu-cir-smoke-v1",
            "status": "succeeded",
            "backend": "sionna.rt.PathSolver",
            "variant": mi.variant(),
            "samples_per_src": samples,
            "cir_shape": list(np.asarray(gains).shape),
            "delay_shape": list(np.asarray(delays).shape),
            "elapsed_s": time.perf_counter() - started,
        }
    except Exception as exc:
        record = {
            "schema_id": "deeptelecom-gpu-cir-smoke-v1",
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_s": time.perf_counter() - started,
        }
    _write(out / f"gpu_cir_smoke_cycle_{cycle:06d}.json", record)
    return record


def run(args: argparse.Namespace) -> int:
    root = Path(args.out).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)
    preflight = gpu_preflight()
    _write(root / "gpu_preflight.json", preflight)
    controller = {
        "schema_id": "deeptelecom-gpu-persistent-controller-v1",
        "status": "preflight",
        "started_utc": datetime.now(UTC).isoformat(),
        "duration_s": args.duration_hours * 3600,
        "interval_s": args.interval_s,
        "device": "gpu",
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "scene_xml": str(Path(args.scene_xml).expanduser().resolve()),
        "gpu_preflight_sha256": hash_file(root / "gpu_preflight.json"),
    }
    _write(root / "controller.json", controller)
    _append(root / "events.jsonl", {"phase": "preflight", **controller, "preflight": preflight})
    if not preflight["gpu_available"]:
        controller.update(
            {
                "status": "blocked_gpu_unavailable",
                "finished_utc": datetime.now(UTC).isoformat(),
                "reason": "NVIDIA nvidia-smi and Mitsuba CUDA variant are required",
            }
        )
        _write(root / "controller.json", controller)
        _append(root / "events.jsonl", {"phase": "blocked", **controller})
        return 2
    manifest = Path(args.manifest).expanduser().resolve()
    scene_xml = Path(args.scene_xml).expanduser().resolve()
    if not manifest.is_file() or not scene_xml.is_file():
        raise FileNotFoundError("manifest or scene XML is missing")
    physical_task_types = [
        "channel_estimation",
        "localization",
        "beamforming",
        "signal_recovery",
        "ber_estimation",
        "cir_diagnostics",
        "ofdm_diagnostics",
        "mimo_csi",
    ]
    data_path = manifest.parent / "data.npz"
    if data_path.is_file():
        with np.load(data_path, allow_pickle=False) as archive:
            if "toa_s" in archive.files and "tdoa_s" in archive.files:
                physical_task_types.extend(("localization_toa", "localization_tdoa"))
    controller["physical_task_types"] = physical_task_types
    controller["status"] = "running"
    _write(root / "controller.json", controller)
    start = time.monotonic()
    cycle = 0
    while time.monotonic() - start < args.duration_hours * 3600:
        cycle_started = time.perf_counter()
        cycle_root = root / "cycles" / f"cycle-{cycle:06d}"
        cir = _gpu_cir_smoke(scene_xml, cycle_root, cycle, args.samples_per_src)
        physical_root = cycle_root / "physical"
        try:
            schedule = run_persistent_physical_experiment(
                manifest,
                physical_root,
                device="gpu",
                task_types=tuple(physical_task_types),
            )
            verification = verify_persistent_physical_run(physical_root)
            physical = {
                "status": "succeeded" if verification["failed"] == 0 else "failed",
                "tasks_succeeded": verification["succeeded"],
                "tasks_failed": verification["failed"],
                "rollback_verified": verification["rollback_verified"],
                "schedule_sha256": hash_file(physical_root / "schedule.json"),
                "run_id": schedule["run_id"],
            }
        except Exception as exc:
            physical = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
        event = {
            "cycle": cycle,
            "gpu_cir": cir,
            "physical": physical,
            "elapsed_s": time.perf_counter() - cycle_started,
            "finished_utc": datetime.now(UTC).isoformat(),
        }
        _write(cycle_root / "cycle.json", event)
        _append(root / "events.jsonl", event)
        cycle += 1
        remaining = args.interval_s - (time.perf_counter() - cycle_started)
        if remaining > 0:
            time.sleep(remaining)
    controller.update({"status": "succeeded", "cycles": cycle, "finished_utc": datetime.now(UTC).isoformat()})
    _write(root / "controller.json", controller)
    _append(root / "events.jsonl", {"phase": "succeeded", **controller})
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scene-xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration-hours", type=float, default=8.0)
    parser.add_argument("--interval-s", type=float, default=60.0)
    parser.add_argument("--samples-per-src", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.duration_hours <= 0 or args.interval_s <= 0 or args.samples_per_src <= 0:
        parser.error("duration-hours, interval-s, and samples-per-src must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
