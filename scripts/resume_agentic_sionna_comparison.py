#!/usr/bin/env python3
"""Resume an interrupted agentic-sionna comparison by cycle number.

This recovery path is intentionally separate from the fresh-run entry point.
It never overwrites an existing cycle and records the recovery in the final
controller and event log.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from run_agentic_sionna_comparison_persistent import (
    _append,
    _mean,
    _run_agentic_scene_smoke,
    _run_deeptelecom_cycle,
    _run_deeptelecom_scene_import,
    _write_json,
)


def _summary(root: Path, controller: dict) -> dict:
    rows = [
        json.loads(path.read_text(encoding="utf8"))
        for path in sorted((root / "cycles").glob("cycle-*/cycle.json"))
    ]
    values = {
        "agentic_scene": [
            row["agentic_scene"]["elapsed_s"]
            for row in rows
            if row["agentic_scene"].get("status") == "succeeded"
        ],
        "deeptelecom_scene_import": [
            row["deeptelecom_scene_import"]["elapsed_s"]
            for row in rows
            if row["deeptelecom_scene_import"].get("status") == "succeeded"
        ],
        "deeptelecom_physical": [
            row["deeptelecom_physical"]["elapsed_s"]
            for row in rows
            if row["deeptelecom_physical"].get("status") == "succeeded"
        ],
    }
    summary = {
        "schema_id": "agentic-sionna-comparison-summary-v1",
        "root": str(root),
        "controller_status": controller["status"],
        "cycles": len(rows),
        "agentic_scene_successful_cycles": sum(
            row["agentic_scene"].get("status") == "succeeded" for row in rows
        ),
        "deeptelecom_scene_import_successful_cycles": sum(
            row["deeptelecom_scene_import"].get("status") == "succeeded" for row in rows
        ),
        "deeptelecom_successful_cycles": sum(
            row["deeptelecom_physical"].get("status") == "succeeded" for row in rows
        ),
        "deeptelecom_tasks_succeeded": sum(
            row["deeptelecom_physical"].get("tasks_succeeded", 0) for row in rows
        ),
        "deeptelecom_tasks_failed": sum(
            row["deeptelecom_physical"].get("tasks_failed", 0) for row in rows
        ),
        "rollback_failures": sum(
            not row["deeptelecom_physical"].get("rollback_verified", False) for row in rows
        ),
        "agentic_scene_elapsed_mean_s": _mean(values["agentic_scene"]),
        "deeptelecom_scene_import_elapsed_mean_s": _mean(values["deeptelecom_scene_import"]),
        "deeptelecom_physical_elapsed_mean_s": _mean(values["deeptelecom_physical"]),
        "agentic_scene_elapsed_min_s": min(values["agentic_scene"]) if values["agentic_scene"] else None,
        "agentic_scene_elapsed_max_s": max(values["agentic_scene"]) if values["agentic_scene"] else None,
        "deeptelecom_scene_import_elapsed_min_s": min(values["deeptelecom_scene_import"])
        if values["deeptelecom_scene_import"]
        else None,
        "deeptelecom_scene_import_elapsed_max_s": max(values["deeptelecom_scene_import"])
        if values["deeptelecom_scene_import"]
        else None,
        "deeptelecom_physical_elapsed_min_s": min(values["deeptelecom_physical"])
        if values["deeptelecom_physical"]
        else None,
        "deeptelecom_physical_elapsed_max_s": max(values["deeptelecom_physical"])
        if values["deeptelecom_physical"]
        else None,
        "inventory": json.loads((root / "inventory.json").read_text(encoding="utf8")),
        "recovery": {
            "resumed_utc": datetime.now(UTC).isoformat(),
            "recovery_cycles": controller.get("recovery_cycles", 0),
            "reason": "application update interrupted the PTY monitor after cycle 450",
        },
        "limitations": [
            "The agentic-sionna scene smoke does not invoke RadioMapSolver on every cycle.",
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
                f"- Agentic-Sionna commit: `{summary['inventory']['agentic_sionna']['commit']}`",
                f"- DeepTelecom commit: `{summary['inventory']['deeptelecom']['commit']}`",
                f"- Cycles: {summary['cycles']}",
                f"- Agentic-Sionna scene smoke successes: {summary['agentic_scene_successful_cycles']}",
                f"- DeepTelecom scene import successes: {summary['deeptelecom_scene_import_successful_cycles']}",
                f"- DeepTelecom physical cycles succeeded: {summary['deeptelecom_successful_cycles']}",
                f"- DeepTelecom tasks succeeded: {summary['deeptelecom_tasks_succeeded']}",
                f"- DeepTelecom tasks failed: {summary['deeptelecom_tasks_failed']}",
                f"- Rollback failures: {summary['rollback_failures']}",
                f"- Agentic-Sionna scene generation mean: {summary['agentic_scene_elapsed_mean_s']} s",
                f"- DeepTelecom scene import mean: {summary['deeptelecom_scene_import_elapsed_mean_s']} s",
                f"- DeepTelecom physical cycle mean: {summary['deeptelecom_physical_elapsed_mean_s']} s",
                "- Recovery: completed after the application update interrupted PTY monitoring",
                "",
                "The scene smoke checks deterministic XML and metadata generation. It does not claim a full Sionna RT speed comparison.",
                "The DeepTelecom side runs channel estimation, geometry-aware localization and wideband beamforming against the live Sionna/RFGPT manifest.",
            ]
        )
        + "\n",
        encoding="utf8",
    )
    return summary


def run(args: argparse.Namespace) -> int:
    root = Path(args.out).expanduser().resolve()
    controller_path = root / "controller.json"
    if not controller_path.is_file():
        raise FileNotFoundError(controller_path)
    controller = json.loads(controller_path.read_text(encoding="utf8"))
    existing = sorted((root / "cycles").glob("cycle-*/cycle.json"))
    existing_ids = {
        int(path.parent.name.split("-")[-1])
        for path in existing
        if path.parent.name.split("-")[-1].isdigit()
    }
    cycle = max(existing_ids, default=-1) + 1
    target = int(args.target_cycles)
    if target <= cycle:
        controller["status"] = "succeeded"
        controller["recovery_cycles"] = 0
        controller["finished_utc"] = datetime.now(UTC).isoformat()
        _write_json(controller_path, controller)
        _append(root / "events.jsonl", {"phase": "recovery_noop", **controller})
        return 0
    controller["status"] = "recovering"
    controller["recovery_started_utc"] = datetime.now(UTC).isoformat()
    controller["recovery_from_cycle"] = cycle
    controller["recovery_target_cycles"] = target
    _write_json(controller_path, controller)
    _append(root / "events.jsonl", {"phase": "recovery_started", **controller})
    recovered = 0
    for number in range(cycle, target):
        started = time.perf_counter()
        cycle_dir = root / "cycles" / f"cycle-{number:06d}"
        if cycle_dir.exists() and any(cycle_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite {cycle_dir}")
        scene = _run_agentic_scene_smoke(args.agentic_repo, cycle_dir / "agentic_scene")
        scene_import = _run_deeptelecom_scene_import(
            cycle_dir / "agentic_scene", cycle_dir / "deeptelecom_scene_import"
        )
        physical = _run_deeptelecom_cycle(
            args.manifest, cycle_dir / "deeptelecom_physical", number, args.device
        )
        event = {
            "cycle": number,
            "started_utc": datetime.now(UTC).isoformat(),
            "agentic_scene": scene,
            "deeptelecom_scene_import": scene_import,
            "deeptelecom_physical": physical,
            "elapsed_s": time.perf_counter() - started,
            "finished_utc": datetime.now(UTC).isoformat(),
            "recovered": True,
        }
        _write_json(cycle_dir / "cycle.json", event)
        _append(root / "events.jsonl", event)
        recovered += 1
        remaining = args.interval_s - (time.perf_counter() - started)
        if remaining > 0:
            time.sleep(remaining)
    controller["status"] = "succeeded"
    controller["recovery_cycles"] = recovered
    controller["cycles"] = target
    controller["finished_utc"] = datetime.now(UTC).isoformat()
    controller["recovery_finished_utc"] = controller["finished_utc"]
    _write_json(controller_path, controller)
    summary = _summary(root, controller)
    _append(root / "events.jsonl", {"phase": "succeeded", **controller, "summary": summary})
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--agentic-repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-cycles", type=int, required=True)
    parser.add_argument("--interval-s", type=float, default=60.0)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args(argv)
    if args.target_cycles <= 0 or args.interval_s <= 0:
        parser.error("target-cycles and interval-s must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
