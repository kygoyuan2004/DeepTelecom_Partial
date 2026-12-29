#!/usr/bin/env python3
"""Run a bounded persistent TOA/TDOA multi-base-station benchmark."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from deeptelecom.physical_task import PhysicalObservation, PhysicalTaskScheduler, verify_persistent_physical_run
from run_localization_toa_tdoa_benchmark import _anchors, _contracts


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def _append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def run(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest).expanduser().resolve()
    root = Path(args.out).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)
    observation = PhysicalObservation.from_manifest(manifest)
    anchors = _anchors(observation)
    started = datetime.now(UTC).isoformat()
    controller = {
        "schema_id": "persistent-localization-toa-tdoa-controller-v1",
        "status": "running",
        "started_utc": started,
        "manifest": str(observation.manifest_path),
        "input_sha256": observation.manifest_sha256,
        "duration_s": args.duration_hours * 3600,
        "interval_s": args.interval_s,
        "task_types": ["localization_toa", "localization_tdoa"],
        "anchor_positions_m": anchors.tolist(),
        "synthetic_timing_observations": True,
        "noise_std_s": args.noise_std_s,
        "clock_bias_ns": args.clock_bias_ns,
        "physical_validation": "unvalidated",
    }
    _write(root / "controller.json", controller)
    events = root / "events.jsonl"
    _append(events, {"phase": "started", "utc": started, **controller})
    start = time.monotonic()
    cycle = 0
    try:
        while time.monotonic() - start < args.duration_hours * 3600:
            cycle_started = time.monotonic()
            run_dir = root / "runs" / f"cycle-{cycle:06d}"
            event = {"cycle": cycle, "started_utc": datetime.now(UTC).isoformat()}
            try:
                toa = _contracts(
                    observation,
                    anchors,
                    noise_std_s=args.noise_std_s,
                    clock_bias_ns=args.clock_bias_ns,
                    seed=args.seed + cycle,
                    task_type="localization_toa",
                )
                tdoa = _contracts(
                    observation,
                    anchors,
                    noise_std_s=args.noise_std_s,
                    clock_bias_ns=args.clock_bias_ns,
                    seed=args.seed + cycle,
                    task_type="localization_tdoa",
                )
                schedule = PhysicalTaskScheduler(
                    observation.manifest_path,
                    run_dir,
                    expected_sha256=observation.manifest_sha256,
                ).run(toa + tdoa)
                verification = verify_persistent_physical_run(run_dir)
                errors = [
                    float(row["metrics"]["position_error_m"])
                    for row in schedule["results"]
                    if row["status"] == "succeeded"
                ]
                event.update(
                    {
                        "status": "succeeded",
                        "run_id": schedule["run_id"],
                        "succeeded": verification["succeeded"],
                        "failed": verification["failed"],
                        "rollback_verified": verification["rollback_verified"],
                        "position_error_mean_m": float(np.mean(errors)),
                        "position_error_max_m": float(np.max(errors)),
                    }
                )
            except Exception as exc:
                event.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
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
    _write(root / "controller.json", controller)
    _append(events, {"phase": controller["status"], **controller})
    return 0 if controller["status"] == "succeeded" else 130


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration-hours", type=float, default=1.0)
    parser.add_argument("--interval-s", type=float, default=60.0)
    parser.add_argument("--noise-std-s", type=float, default=0.25e-9)
    parser.add_argument("--clock-bias-ns", type=float, default=35.0)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args(argv)
    if args.duration_hours <= 0 or args.interval_s <= 0 or args.noise_std_s < 0:
        parser.error("duration-hours and interval-s must be positive, noise nonnegative")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

