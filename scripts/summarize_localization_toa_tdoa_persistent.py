#!/usr/bin/env python3
"""Summarize a persistent TOA/TDOA localization sweep."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def summarize(root: str | Path) -> dict:
    folder = Path(root).expanduser().resolve()
    events = folder / "events.jsonl"
    rows = [
        json.loads(line)
        for line in events.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    cycles = [row for row in rows if "cycle" in row and row.get("status") == "succeeded"]
    errors = [row["position_error_max_m"] for row in cycles]
    means = [row["position_error_mean_m"] for row in cycles]
    summary = {
        "schema_id": "persistent-localization-toa-tdoa-summary-v1",
        "root": str(folder),
        "cycles": len(cycles),
        "successful_cycles": len(cycles),
        "failed_cycles": sum(row.get("status") == "failed" for row in rows if "cycle" in row),
        "tasks_succeeded": sum(row.get("succeeded", 0) for row in cycles),
        "tasks_failed": sum(row.get("failed", 0) for row in cycles),
        "rollback_failures": sum(not row.get("rollback_verified", False) for row in cycles),
        "cycle_mean_position_error_mean_m": statistics.mean(means) if means else None,
        "cycle_mean_position_error_max_m": max(means) if means else None,
        "all_cycle_position_error_max_m": max(errors) if errors else None,
        "all_cycle_position_error_min_m": min(errors) if errors else None,
        "physical_validation": "unvalidated",
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    report = [
        "# Persistent TOA/TDOA localization summary",
        "",
        f"- Cycles: {summary['cycles']}",
        f"- Succeeded tasks: {summary['tasks_succeeded']}",
        f"- Failed tasks: {summary['tasks_failed']}",
        f"- Rollback failures: {summary['rollback_failures']}",
        f"- Mean cycle position error: {summary['cycle_mean_position_error_mean_m']} m",
        f"- Maximum cycle mean error: {summary['cycle_mean_position_error_max_m']} m",
        f"- Maximum error observed in a cycle: {summary['all_cycle_position_error_max_m']} m",
        "- Timing observations: synthetic geometry benchmark",
        "- Physical validation: unvalidated",
        "",
    ]
    (folder / "summary.md").write_text("\n".join(report), encoding="utf8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(summarize(args.root), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

