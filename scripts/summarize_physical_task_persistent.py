#!/usr/bin/env python3
"""Summarize completed persistent physical-task cycles."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _rows(root: Path):
    for path in sorted((root / "runs").glob("cycle-*/schedule.json")):
        schedule = json.loads(path.read_text(encoding="utf8"))
        rows = schedule.get("results", [])
        channel = [r["metrics"] for r in rows if r.get("task_type") == "channel_estimation"]
        localization = [r["metrics"] for r in rows if r.get("task_type") == "localization"]
        beamforming = [r["metrics"] for r in rows if r.get("task_type") == "beamforming"]
        ofdm = [r["metrics"] for r in rows if r.get("task_type") == "ofdm_diagnostics"]
        mimo = [r["metrics"] for r in rows if r.get("task_type") == "mimo_csi"]
        toa = [r["metrics"] for r in rows if r.get("task_type") == "localization_toa"]
        tdoa = [r["metrics"] for r in rows if r.get("task_type") == "localization_tdoa"]
        ofdm_sources = [source for item in ofdm for source in item.get("sources", [])]
        yield {
            "cycle": path.parent.name,
            "run_id": schedule.get("run_id"),
            "status": "succeeded" if all(r.get("status") == "succeeded" for r in rows) else "failed",
            "succeeded": sum(r.get("status") == "succeeded" for r in rows),
            "failed": sum(r.get("status") == "failed" for r in rows),
            "rollback_verified": bool(schedule.get("rollback_verified")),
            "channel_cfr_nmse_mean": _mean([r.get("cfr_nmse") for r in channel]),
            "channel_tap_nmse_mean": _mean([r.get("tap_nmse") for r in channel]),
            "localization_error_mean_m": _mean([r.get("position_error_m") for r in localization]),
            "localization_uncertainty_mean_m": _mean(
                [r.get("uncertainty_radius_m") for r in localization]
            ),
            "localization_range_residual_mean_m": _mean(
                [r.get("range_residual_rms_m") for r in localization]
            ),
            "localization_geometry_condition_mean": _mean(
                [r.get("geometry_condition_number") for r in localization]
            ),
            "beamforming_gain_mean_db": _mean([r.get("beamforming_gain_db") for r in beamforming]),
            "ofdm_papr_mean_db": _mean([r.get("papr_db_mean") for r in ofdm_sources]),
            "ofdm_spectral_flatness_mean": _mean(
                [r.get("spectral_flatness_mean") for r in ofdm_sources]
            ),
            "mimo_condition_mean": _mean([r.get("condition_number") for r in mimo]),
            "toa_position_error_mean_m": _mean([r.get("position_error_m") for r in toa]),
            "toa_residual_mean_m": _mean([r.get("residual_rms_m") for r in toa]),
            "tdoa_position_error_mean_m": _mean([r.get("position_error_m") for r in tdoa]),
            "tdoa_residual_mean_m": _mean([r.get("residual_rms_m") for r in tdoa]),
        }


def _mean(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize(root: Path):
    rows = list(_rows(root))
    good = [row for row in rows if row["status"] == "succeeded"]
    summary = {
        "schema_id": "persistent-physical-summary-v1",
        "root": str(root),
        "cycles": len(rows),
        "successful_cycles": len(good),
        "failed_cycles": len(rows) - len(good),
        "tasks_succeeded": sum(row["succeeded"] for row in rows),
        "tasks_failed": sum(row["failed"] for row in rows),
        "rollback_failures": sum(not row["rollback_verified"] for row in rows),
        "channel_cfr_nmse_min": _min(row["channel_cfr_nmse_mean"] for row in rows),
        "channel_cfr_nmse_max": _max(row["channel_cfr_nmse_mean"] for row in rows),
        "localization_error_min_m": _min(row["localization_error_mean_m"] for row in rows),
        "localization_error_max_m": _max(row["localization_error_mean_m"] for row in rows),
        "localization_range_residual_min_m": _min(
            row["localization_range_residual_mean_m"] for row in rows
        ),
        "localization_range_residual_max_m": _max(
            row["localization_range_residual_mean_m"] for row in rows
        ),
        "localization_geometry_condition_min": _min(
            row["localization_geometry_condition_mean"] for row in rows
        ),
        "localization_geometry_condition_max": _max(
            row["localization_geometry_condition_mean"] for row in rows
        ),
        "beamforming_gain_min_db": _min(row["beamforming_gain_mean_db"] for row in rows),
        "beamforming_gain_max_db": _max(row["beamforming_gain_mean_db"] for row in rows),
        "ofdm_papr_min_db": _min(row["ofdm_papr_mean_db"] for row in rows),
        "ofdm_papr_max_db": _max(row["ofdm_papr_mean_db"] for row in rows),
        "ofdm_spectral_flatness_min": _min(row["ofdm_spectral_flatness_mean"] for row in rows),
        "ofdm_spectral_flatness_max": _max(row["ofdm_spectral_flatness_mean"] for row in rows),
        "mimo_condition_min": _min(row["mimo_condition_mean"] for row in rows),
        "mimo_condition_max": _max(row["mimo_condition_mean"] for row in rows),
        "toa_position_error_min_m": _min(row["toa_position_error_mean_m"] for row in rows),
        "toa_position_error_max_m": _max(row["toa_position_error_mean_m"] for row in rows),
        "tdoa_position_error_min_m": _min(row["tdoa_position_error_mean_m"] for row in rows),
        "tdoa_position_error_max_m": _max(row["tdoa_position_error_mean_m"] for row in rows),
        "rows": rows,
        "physical_validation": "unvalidated",
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    fields = list(rows[0]) if rows else ["cycle", "status"]
    with (root / "summary.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Persistent physical-task summary",
        "",
        f"- Cycles: {summary['cycles']}",
        f"- Successful cycles: {summary['successful_cycles']}",
        f"- Failed cycles: {summary['failed_cycles']}",
        f"- Succeeded tasks: {summary['tasks_succeeded']}",
        f"- Failed tasks: {summary['tasks_failed']}",
        f"- Rollback failures: {summary['rollback_failures']}",
        f"- Channel CFR NMSE range: {summary['channel_cfr_nmse_min']} to {summary['channel_cfr_nmse_max']}",
        f"- Localization error range: {summary['localization_error_min_m']} m to {summary['localization_error_max_m']} m",
        f"- Localization range residual: {summary['localization_range_residual_min_m']} m to {summary['localization_range_residual_max_m']} m",
        f"- Localization geometry condition number: {summary['localization_geometry_condition_min']} to {summary['localization_geometry_condition_max']}",
        f"- Beamforming gain range: {summary['beamforming_gain_min_db']} dB to {summary['beamforming_gain_max_db']} dB",
        f"- OFDM PAPR mean range: {summary['ofdm_papr_min_db']} dB to {summary['ofdm_papr_max_db']} dB",
        f"- OFDM spectral flatness range: {summary['ofdm_spectral_flatness_min']} to {summary['ofdm_spectral_flatness_max']}",
        f"- CSI condition number range: {summary['mimo_condition_min']} to {summary['mimo_condition_max']}",
        f"- TOA position error range: {summary['toa_position_error_min_m']} m to {summary['toa_position_error_max_m']} m",
        f"- TDOA position error range: {summary['tdoa_position_error_min_m']} m to {summary['tdoa_position_error_max_m']} m",
        "- Physical validation: unvalidated",
        "",
    ]
    (root / "summary.md").write_text("\n".join(report), encoding="utf8")
    return summary


def _min(values):
    values = [v for v in values if v is not None]
    return min(values) if values else None


def _max(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(summarize(args.root.expanduser().resolve()), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
