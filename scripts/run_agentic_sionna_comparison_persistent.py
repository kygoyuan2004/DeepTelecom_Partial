#!/usr/bin/env python3
"""Persistent, reproducible comparison against the upstream agentic-sionna repo.

The experiment keeps the two systems in separate output trees.  It records a
static capability inventory, a lightweight agentic-sionna apartment-generation
smoke, and the current DeepTelecom physical-task scheduler on the same live
Sionna/RFGPT manifest.  The smoke test does not pretend to be a full
ray-tracing comparison.  It measures the scene-construction path and records
whether the optional runtime dependencies are available.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deeptelecom.bundle import hash_file
from deeptelecom.physical_task import (
    PhysicalObservation,
    PhysicalTaskContract,
    PhysicalTaskScheduler,
    default_contracts,
    verify_persistent_physical_run,
)
from deeptelecom.scene_import import import_scene_package, verify_scene_import


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def _append(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _count_tasks(agentic_repo: Path) -> dict[str, Any]:
    path = agentic_repo / "benchmark/tasks/tasks.json"
    if not path.is_file():
        return {"total": None, "by_tier": {}, "by_capability": {}}
    data = json.loads(path.read_text(encoding="utf8"))
    tasks = data.get("tasks", [])
    by_tier: dict[str, int] = {}
    by_capability: dict[str, int] = {}
    for task in tasks:
        tier = str(task.get("tier", "unknown"))
        capability = str(task.get("capability", "unknown"))
        by_tier[tier] = by_tier.get(tier, 0) + 1
        by_capability[capability] = by_capability.get(capability, 0) + 1
    return {
        "total": len(tasks),
        "version": data.get("version"),
        "by_tier": dict(sorted(by_tier.items())),
        "by_capability": dict(sorted(by_capability.items())),
    }


def _inventory(agentic_repo: Path, deeptelecom_repo: Path, manifest: Path) -> dict[str, Any]:
    agentic_flags = {
        "natural_language_scene_builder": (agentic_repo / "web/routes/chat.py").is_file(),
        "web_dashboard": (agentic_repo / "web/dashboard_app.py").is_file(),
        "multi_room_apartment_generator": (agentic_repo / "scripts/generate_apartment.py").is_file(),
        "gltf_scene_export": (agentic_repo / "src/exporters/gltf.py").is_file(),
        "sionna_rt_coverage_backend": (agentic_repo / "src/wireless/sionna_rt_backend.py").is_file(),
        "osm_import": (agentic_repo / "src/osm").is_dir(),
        "3d_future_catalog": "3D-FUTURE" in (agentic_repo / "README.md").read_text(encoding="utf8"),
        "benchmark_verifier": (agentic_repo / "benchmark/verifier.py").is_file(),
        "self_evolving_skill": (agentic_repo / ".claude/skills/rf-simulator").is_dir(),
        "physical_channel_library": (agentic_repo / "src/wireless/channel.py").is_file(),
        "ris_task_family": any(
            "ris" in str(task.get("capability", "")).lower()
            for task in json.loads((agentic_repo / "benchmark/tasks/tasks.json").read_text(encoding="utf8")).get("tasks", [])
        )
        if (agentic_repo / "benchmark/tasks/tasks.json").is_file()
        else False,
    }
    deep_flags = {
        "real_matlab_rfgpt_waveforms": (deeptelecom_repo / "signal_channel/rfgpt_bridge.py").is_file(),
        "live_sionna_path_cir_cfr": (deeptelecom_repo / "signal_channel/sionna_adapter.py").is_file(),
        "weather_itu_gas_rain_fog": (deeptelecom_repo / "src/deeptelecom/weather").is_dir(),
        "ris_control_and_optimization": (deeptelecom_repo / "src/deeptelecom/ris_optimize.py").is_file(),
        "uav_echo_and_stft": (deeptelecom_repo / "src/deeptelecom/radar.py").is_file(),
        "gateway_allocator_and_rollback": (deeptelecom_repo / "src/deeptelecom/agentic_gateway/allocator.py").is_file(),
        "persistent_controller": (deeptelecom_repo / "scripts/run_physical_task_persistent.py").is_file(),
        "physical_task_channel_estimation": True,
        "physical_task_localization": True,
        "physical_task_beamforming": True,
        "manifest_hash_replay": (deeptelecom_repo / "src/deeptelecom/physical_task.py").is_file(),
        "city_and_scene_presets": (deeptelecom_repo / "src/deeptelecom/presets").is_dir(),
    }
    return {
        "schema_id": "agentic-sionna-comparison-inventory-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "agentic_sionna": {
            "repo": str(agentic_repo),
            "commit": _git_commit(agentic_repo),
            "flags": agentic_flags,
            "benchmark": _count_tasks(agentic_repo),
        },
        "deeptelecom": {
            "repo": str(deeptelecom_repo),
            "commit": _git_commit(deeptelecom_repo),
            "manifest": str(manifest),
            "manifest_sha256": _sha256(manifest),
            "flags": deep_flags,
            "physical_task_types": ["channel_estimation", "localization", "beamforming"],
        },
    }


def _load_apartment_generator(agentic_repo: Path):
    module_path = agentic_repo / "scripts/generate_apartment.py"
    if not module_path.is_file():
        raise FileNotFoundError(module_path)
    name = "agentic_sionna_generate_apartment"
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run_agentic_scene_smoke(agentic_repo: Path, out: Path) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        module = _load_apartment_generator(agentic_repo)
        out.mkdir(parents=True, exist_ok=True)
        module.generate_apartment(
            [dict(item) for item in module.PRESETS["studio"]],
            out,
            seed=42,
            log=lambda _message: None,
        )
        files = sorted(path.name for path in out.iterdir() if path.is_file())
        return {
            "status": "succeeded",
            "elapsed_s": time.perf_counter() - started,
            "files": files,
            "scene_xml_sha256": _sha256(out / "scene.xml") if (out / "scene.xml").is_file() else None,
            "scene_state_sha256": _sha256(out / "scene_state.json")
            if (out / "scene_state.json").is_file()
            else None,
            "gltf_present": (out / "scene.glb").is_file(),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "elapsed_s": time.perf_counter() - started,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _contracts(manifest: Path, cycle: int, device: str) -> list[PhysicalTaskContract]:
    base = default_contracts(manifest)
    variants = {
        "channel_estimation": {"nfft": (128, 256, 512)[cycle % 3]},
        "localization": {
            "method": "hybrid_geometry",
            "height_prior_m": 1.5,
            "weight_exponent": 1.0,
            "range_bias_db": (-3.0, 0.0, 3.0)[cycle % 3],
        },
        "beamforming": {"power_budget": (0.5, 1.0, 2.0)[cycle % 3]},
    }
    return [
        item.model_copy(
            update={
                "task_id": f"{item.task_id}-comparison-cycle-{cycle:06d}",
                "device": device,
                "parameters": variants[item.task_type],
            }
        )
        for item in base
    ]


def _run_deeptelecom_cycle(manifest: Path, out: Path, cycle: int, device: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        observation = PhysicalObservation.from_manifest(manifest)
        schedule = PhysicalTaskScheduler(
            manifest,
            out,
            device=device,
            expected_sha256=observation.manifest_sha256,
        ).run(_contracts(manifest, cycle, device))
        verification = verify_persistent_physical_run(out)
        return {
            "status": "succeeded" if verification["failed"] == 0 else "failed",
            "elapsed_s": time.perf_counter() - started,
            "run_id": schedule.get("run_id"),
            "tasks_succeeded": verification.get("succeeded", 0),
            "tasks_failed": verification.get("failed", 0),
            "rollback_verified": verification.get("rollback_verified", False),
            "schedule_sha256": hash_file(out / "schedule.json"),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "elapsed_s": time.perf_counter() - started,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _run_deeptelecom_scene_import(source: Path, out: Path) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        record = import_scene_package(source, out, source_system="agentic-sionna")
        receipt = verify_scene_import(out / "scene_import.json")
        return {
            "status": "succeeded" if receipt["passed"] else "failed",
            "elapsed_s": time.perf_counter() - started,
            "geometry_count": len(record["geometry"]),
            "metadata_count": len(record["metadata"]),
            "checked_files": receipt["checked_files"],
            "passed": receipt["passed"],
        }
    except Exception as exc:
        return {
            "status": "failed",
            "elapsed_s": time.perf_counter() - started,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def run(args: argparse.Namespace) -> int:
    agentic_repo = Path(args.agentic_repo).expanduser().resolve()
    deeptelecom_repo = Path(args.deeptelecom_repo).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve()
    root = Path(args.out).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"comparison output is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    inventory = _inventory(agentic_repo, deeptelecom_repo, manifest)
    _write_json(root / "inventory.json", inventory)
    controller = {
        "schema_id": "agentic-sionna-comparison-controller-v1",
        "status": "running",
        "started_utc": datetime.now(UTC).isoformat(),
        "agentic_sionna_commit": inventory["agentic_sionna"]["commit"],
        "deeptelecom_commit": inventory["deeptelecom"]["commit"],
        "manifest_sha256": inventory["deeptelecom"]["manifest_sha256"],
        "duration_s": args.duration_hours * 3600,
        "interval_s": args.interval_s,
        "device": args.device,
        "comparison_scope": "scene-generation smoke plus live physical-task scheduler",
    }
    _write_json(root / "controller.json", controller)
    events = root / "events.jsonl"
    _append(events, {"phase": "started", **controller})
    start = time.monotonic()
    cycle = 0
    scene_times: list[float] = []
    physical_times: list[float] = []
    scene_success = 0
    physical_success = 0
    import_success = 0
    physical_tasks = 0
    try:
        while time.monotonic() - start < args.duration_hours * 3600:
            cycle_started = time.monotonic()
            cycle_dir = root / "cycles" / f"cycle-{cycle:06d}"
            scene = _run_agentic_scene_smoke(agentic_repo, cycle_dir / "agentic_scene")
            scene_import = _run_deeptelecom_scene_import(
                cycle_dir / "agentic_scene", cycle_dir / "deeptelecom_scene_import"
            )
            physical = _run_deeptelecom_cycle(
                manifest,
                cycle_dir / "deeptelecom_physical",
                cycle,
                args.device,
            )
            event = {
                "cycle": cycle,
                "started_utc": datetime.now(UTC).isoformat(),
                "agentic_scene": scene,
                "deeptelecom_scene_import": scene_import,
                "deeptelecom_physical": physical,
                "elapsed_s": time.perf_counter() - cycle_started,
                "finished_utc": datetime.now(UTC).isoformat(),
            }
            _write_json(cycle_dir / "cycle.json", event)
            _append(events, event)
            scene_times.append(float(scene["elapsed_s"]))
            physical_times.append(float(physical["elapsed_s"]))
            scene_success += scene["status"] == "succeeded"
            import_success += scene_import["status"] == "succeeded"
            physical_success += physical["status"] == "succeeded"
            physical_tasks += int(physical.get("tasks_succeeded", 0))
            cycle += 1
            remaining = args.interval_s - (time.monotonic() - cycle_started)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        controller["status"] = "interrupted"
    else:
        controller["status"] = "succeeded"
    controller.update(
        {
            "finished_utc": datetime.now(UTC).isoformat(),
            "cycles": cycle,
            "elapsed_s": time.monotonic() - start,
        }
    )
    _write_json(root / "controller.json", controller)
    summary = {
        "schema_id": "agentic-sionna-comparison-summary-v1",
        "root": str(root),
        "controller_status": controller["status"],
        "cycles": cycle,
        "agentic_scene_successful_cycles": scene_success,
        "deeptelecom_scene_import_successful_cycles": import_success,
        "deeptelecom_successful_cycles": physical_success,
        "deeptelecom_tasks_succeeded": physical_tasks,
        "agentic_scene_elapsed_mean_s": _mean(scene_times),
        "deeptelecom_physical_elapsed_mean_s": _mean(physical_times),
        "agentic_scene_elapsed_min_s": min(scene_times) if scene_times else None,
        "agentic_scene_elapsed_max_s": max(scene_times) if scene_times else None,
        "deeptelecom_physical_elapsed_min_s": min(physical_times) if physical_times else None,
        "deeptelecom_physical_elapsed_max_s": max(physical_times) if physical_times else None,
        "inventory": inventory,
        "limitations": [
            "The agentic-sionna scene smoke does not invoke RadioMapSolver.",
            "The two repositories use different input contracts, so elapsed times are indicative rather than a scientific speed ranking.",
            "Physical validation remains unvalidated until an external calibrated reference is supplied.",
        ],
    }
    _write_json(root / "summary.json", summary)
    (root / "summary.md").write_text(
        "\n".join(
            [
                "# Agentic-Sionna comparison persistent experiment",
                "",
                f"- Agentic-Sionna commit: `{inventory['agentic_sionna']['commit']}`",
                f"- DeepTelecom commit: `{inventory['deeptelecom']['commit']}`",
                f"- Cycles: {cycle}",
                f"- Agentic-Sionna scene smoke successes: {scene_success}",
                f"- DeepTelecom scene import successes: {import_success}",
                f"- DeepTelecom physical cycles succeeded: {physical_success}",
                f"- DeepTelecom physical tasks succeeded: {physical_tasks}",
                f"- Agentic-Sionna scene generation mean: {summary['agentic_scene_elapsed_mean_s']} s",
                f"- DeepTelecom physical cycle mean: {summary['deeptelecom_physical_elapsed_mean_s']} s",
                "",
                "The scene smoke checks deterministic XML and metadata generation. It does not claim a full Sionna RT speed comparison.",
                "The DeepTelecom side runs channel estimation, geometry-aware localization and wideband beamforming against the live Sionna/RFGPT manifest.",
            ]
        )
        + "\n",
        encoding="utf8",
    )
    _append(events, {"phase": controller["status"], **controller})
    return 0 if controller["status"] == "succeeded" else 130


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentic-repo", type=Path, required=True)
    parser.add_argument("--deeptelecom-repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration-hours", type=float, default=8.0)
    parser.add_argument("--interval-s", type=float, default=60.0)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args(argv)
    if args.duration_hours <= 0 or args.interval_s <= 0:
        parser.error("duration-hours and interval-s must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
