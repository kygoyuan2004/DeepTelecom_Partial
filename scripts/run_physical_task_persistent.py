#!/usr/bin/env python3
"""Run a bounded, restartable multi-agent physical-task sweep.

The controller keeps one immutable result directory per cycle.  It is a local
research runner.  It does not dispatch hardware commands or create an external
scheduled job.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from deeptelecom.bundle import hash_file
from deeptelecom.physical_task import (
    PhysicalObservation,
    PhysicalTaskContract,
    PhysicalTaskScheduler,
    default_contracts,
    verify_persistent_physical_run,
)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def _append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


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
    result = []
    for item in base:
        params = variants[item.task_type]
        result.append(
            item.model_copy(
                update={
                    "task_id": f"{item.task_id}-cycle-{cycle:06d}",
                    "device": device,
                    "parameters": params,
                }
            )
        )
    return result


def run(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest).expanduser().resolve()
    root = Path(args.out).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"persistent output is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    runs = root / "runs"
    runs.mkdir()
    events = root / "events.jsonl"
    observation = PhysicalObservation.from_manifest(manifest)
    start = time.monotonic()
    started_utc = datetime.now(UTC).isoformat()
    controller = {
        "schema_id": "persistent-physical-controller-v1",
        "status": "running",
        "started_utc": started_utc,
        "manifest": str(observation.manifest_path),
        "input_sha256": observation.manifest_sha256,
        "device": args.device,
        "duration_s": args.duration_hours * 3600,
        "interval_s": args.interval_s,
        "task_types": ["channel_estimation", "localization", "beamforming"],
        "policy": "one immutable run per cycle, deterministic adapter baselines",
        "physical_validation": "unvalidated",
    }
    _write_json(root / "controller.json", controller)
    _append(events, {"phase": "started", "utc": started_utc, **controller})
    cycle = 0
    try:
        while time.monotonic() - start < args.duration_hours * 3600:
            cycle_started = time.monotonic()
            run_dir = runs / f"cycle-{cycle:06d}"
            event = {"cycle": cycle, "started_utc": datetime.now(UTC).isoformat()}
            try:
                contracts = _contracts(manifest, cycle, args.device)
                schedule = PhysicalTaskScheduler(
                    manifest, run_dir, device=args.device, expected_sha256=observation.manifest_sha256
                ).run(contracts)
                verification = verify_persistent_physical_run(run_dir)
                event.update(
                    {
                        "status": "succeeded",
                        "run_id": schedule["run_id"],
                        "schedule_sha256": hash_file(run_dir / "schedule.json"),
                        "succeeded": verification["succeeded"],
                        "failed": verification["failed"],
                        "rollback_verified": verification["rollback_verified"],
                    }
                )
            except Exception as exc:
                event.update(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            event["finished_utc"] = datetime.now(UTC).isoformat()
            event["elapsed_s"] = time.monotonic() - cycle_started
            _append(events, event)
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
    _append(events, {"phase": controller["status"], **controller})
    return 0 if controller["status"] == "succeeded" else 130


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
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
