#!/usr/bin/env python3
"""Run a reproducible multi-base-station TOA/TDOA localization benchmark.

The timing observations are generated from the receiver coordinates in the
verified signal manifest.  This is an algorithm benchmark, not a claim that
the current two-base-station Sionna run already contains four physical sites.
When a live run emits ``toa_s`` and ``tdoa_s``, the same adapters can consume
those arrays directly without this synthetic-observation mode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deeptelecom.physical_task import (
    PhysicalObservation,
    PhysicalTaskContract,
    PhysicalTaskScheduler,
    verify_persistent_physical_run,
)


C_M_S = 299_792_458.0


def _anchors(observation: PhysicalObservation) -> np.ndarray:
    current = np.asarray(observation.arrays["tx_m"], dtype=float)
    if current.shape[0] >= 4:
        return current
    center = np.mean(current, axis=0)
    span = max(float(np.ptp(current[:, 0])), float(np.ptp(current[:, 1])), 20.0)
    height = float(np.mean(current[:, 2]))
    extras = np.asarray(
        [
            [center[0] - span, center[1] + span, height],
            [center[0] + span, center[1] + span, height],
        ],
        dtype=float,
    )
    return np.vstack([current, extras])


def _contracts(
    observation: PhysicalObservation,
    anchors: np.ndarray,
    *,
    noise_std_s: float,
    clock_bias_ns: float,
    seed: int,
    task_type: str,
) -> list[PhysicalTaskContract]:
    rng = np.random.default_rng(seed)
    contracts = []
    common = {
        "anchor_positions_m": anchors.tolist(),
        "dimension": 2,
        "height_prior_m": 1.5,
        "c_m_s": C_M_S,
        "noise_std_s": noise_std_s,
        "observation_source": "synthetic_geometry_from_verified_manifest",
    }
    for receiver_index, receiver_id in enumerate(observation.receivers):
        target = np.asarray(observation.arrays["rx_m"][receiver_index], dtype=float)
        truth_toa = np.linalg.norm(anchors - target, axis=1) / C_M_S
        clock_bias = (clock_bias_ns + 5.0 * receiver_index) * 1e-9
        toa = truth_toa + clock_bias + rng.normal(0.0, noise_std_s, size=len(anchors))
        if task_type == "localization_toa":
            measurements = {"toa_s": toa.tolist()}
        else:
            measurements = {"tdoa_s": (toa - toa[0]).tolist(), "reference_anchor": 0}
        contracts.append(
            PhysicalTaskContract(
                task_id=f"{task_type}-{receiver_id}",
                task_type=task_type,
                agent_role="localization_agent",
                input_manifest=str(observation.manifest_path),
                input_sha256=observation.manifest_sha256,
                receiver_id=receiver_id,
                parameters={**common, **measurements},
            )
        )
    return contracts


def _run(
    observation: PhysicalObservation,
    out: Path,
    contracts: list[PhysicalTaskContract],
) -> dict:
    schedule = PhysicalTaskScheduler(
        observation.manifest_path,
        out,
        device="cpu",
        expected_sha256=observation.manifest_sha256,
    ).run(contracts)
    verification = verify_persistent_physical_run(out)
    errors = [
        float(row["metrics"]["position_error_m"])
        for row in schedule["results"]
        if row["status"] == "succeeded" and row["metrics"].get("position_error_m") is not None
    ]
    return {
        "run_id": schedule["run_id"],
        "output": str(out),
        "succeeded": verification["succeeded"],
        "failed": verification["failed"],
        "rollback_verified": verification["rollback_verified"],
        "position_error_mean_m": float(np.mean(errors)) if errors else None,
        "position_error_max_m": float(np.max(errors)) if errors else None,
        "position_error_values_m": errors,
    }


def run_benchmark(args: argparse.Namespace) -> dict:
    manifest = Path(args.manifest).expanduser().resolve()
    root = Path(args.out).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)
    observation = PhysicalObservation.from_manifest(manifest)
    anchors = _anchors(observation)
    baseline_contracts = []
    for receiver_id in observation.receivers:
        baseline_contracts.append(
            PhysicalTaskContract(
                task_id=f"baseline-{receiver_id}",
                task_type="localization",
                agent_role="localization_agent",
                input_manifest=str(observation.manifest_path),
                input_sha256=observation.manifest_sha256,
                receiver_id=receiver_id,
                parameters={"method": "hybrid_geometry", "height_prior_m": 1.5},
            )
        )
    toa = _run(observation, root / "toa", _contracts(observation, anchors, noise_std_s=args.noise_std_s, clock_bias_ns=args.clock_bias_ns, seed=args.seed, task_type="localization_toa"))
    tdoa = _run(observation, root / "tdoa", _contracts(observation, anchors, noise_std_s=args.noise_std_s, clock_bias_ns=args.clock_bias_ns, seed=args.seed, task_type="localization_tdoa"))
    baseline = _run(observation, root / "baseline", baseline_contracts)
    result = {
        "schema_id": "deeptelecom-localization-toa-tdoa-benchmark-v1",
        "manifest": str(observation.manifest_path),
        "manifest_sha256": observation.manifest_sha256,
        "synthetic_timing_observations": True,
        "observation_source": "synthetic_geometry_from_verified_manifest",
        "anchor_positions_m": anchors.tolist(),
        "anchor_count": int(len(anchors)),
        "noise_std_s": args.noise_std_s,
        "clock_bias_ns": args.clock_bias_ns,
        "baseline": baseline,
        "toa": toa,
        "tdoa": tdoa,
        "interpretation": "TOA/TDOA results validate the estimator with four anchors. They are not a four-site live Sionna claim until those anchors and timing arrays are generated by the channel worker.",
    }
    (root / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    report = [
        "# Multi-base-station TOA/TDOA localization benchmark",
        "",
        f"- Anchors: {len(anchors)}",
        f"- Timing noise RMS: {args.noise_std_s:.3g} s",
        f"- TOA mean/max error: {toa['position_error_mean_m']:.6g} / {toa['position_error_max_m']:.6g} m",
        f"- TDOA mean/max error: {tdoa['position_error_mean_m']:.6g} / {tdoa['position_error_max_m']:.6g} m",
        f"- Existing hybrid baseline mean/max error: {baseline['position_error_mean_m']:.6g} / {baseline['position_error_max_m']:.6g} m",
        "",
        "The timing measurements are synthetic and derived from receiver labels in the verified manifest. Replace them with live `toa_s` and `tdoa_s` arrays from Sionna before reporting a physical-layer accuracy claim.",
    ]
    (root / "benchmark.md").write_text("\n".join(report) + "\n", encoding="utf8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise-std-s", type=float, default=0.25e-9)
    parser.add_argument("--clock-bias-ns", type=float, default=35.0)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args(argv)
    if args.noise_std_s < 0 or args.clock_bias_ns < -1e6 or args.clock_bias_ns > 1e6:
        parser.error("invalid timing noise or clock bias")
    print(json.dumps(run_benchmark(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

