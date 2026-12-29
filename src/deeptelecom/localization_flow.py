"""Live TOA/TDOA localization orchestration for signal-channel runs.

This module binds the path delays emitted by the live Sionna worker to the
existing physical-task scheduler.  It deliberately keeps the receiver labels
from the simulation as diagnostics and records that the timing observations
come from live path delays, rather than from synthetic geometry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .physical_task import (
    PhysicalObservation,
    PhysicalTaskContract,
    PhysicalTaskScheduler,
    verify_persistent_physical_run,
)


C_M_S = 299_792_458.0


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _check_timing(obs: PhysicalObservation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return live TOA, TDOA and validity arrays with strict shape checks."""
    toa = np.asarray(obs.arrays.get("toa_s"), dtype=float)
    tdoa = np.asarray(obs.arrays.get("tdoa_s"), dtype=float)
    valid = np.asarray(obs.arrays.get("toa_valid"), dtype=bool)
    expected = (len(obs.receivers), len(obs.transmitters))
    if toa.shape != expected or tdoa.shape != expected or valid.shape != expected:
        raise ValueError(
            f"live Sionna timing arrays must all have shape {expected}, "
            f"got toa={toa.shape}, tdoa={tdoa.shape}, valid={valid.shape}"
        )
    if len(obs.transmitters) < 4:
        raise ValueError("live TOA/TDOA localization requires at least four transmitters")
    if not np.isfinite(toa).all() or not np.isfinite(tdoa).all() or not valid.all():
        raise ValueError("live Sionna timing arrays contain invalid or missing paths")
    return toa, tdoa, valid


def run_live_toa_tdoa(
    manifest: str | Path,
    out: str | Path,
    *,
    height_prior_m: float = 1.5,
    dimension: int = 2,
    c_m_s: float = C_M_S,
) -> dict[str, Any]:
    """Run TOA and TDOA tasks from live Sionna path delays.

    The output directory contains the normal persistent physical-task schedule
    plus a compact ``localization.json`` and human-readable ``localization.md``.
    """
    manifest_path = Path(manifest).expanduser().resolve()
    output = Path(out).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if not np.isfinite(float(height_prior_m)):
        raise ValueError("height_prior_m must be finite")
    if c_m_s <= 0 or not np.isfinite(float(c_m_s)):
        raise ValueError("c_m_s must be positive and finite")

    observation = PhysicalObservation.from_manifest(manifest_path)
    toa, tdoa, _ = _check_timing(observation)
    anchors = np.asarray(observation.arrays["tx_m"], dtype=float)
    common = {
        "anchor_positions_m": anchors.tolist(),
        "dimension": dimension,
        "height_prior_m": float(height_prior_m),
        "c_m_s": float(c_m_s),
        "reference_anchor": 0,
        "observation_source": "live_sionna_path_delays",
    }
    contracts: list[PhysicalTaskContract] = []
    for receiver_index, receiver_id in enumerate(observation.receivers):
        contracts.append(
            PhysicalTaskContract(
                task_id=f"live-toa-{receiver_id}",
                task_type="localization_toa",
                agent_role="localization_agent",
                input_manifest=str(observation.manifest_path),
                input_sha256=observation.manifest_sha256,
                receiver_id=receiver_id,
                priority=4,
                estimated_cost=0.12,
                parameters={**common, "toa_s": toa[receiver_index].tolist()},
            )
        )
        contracts.append(
            PhysicalTaskContract(
                task_id=f"live-tdoa-{receiver_id}",
                task_type="localization_tdoa",
                agent_role="localization_agent",
                input_manifest=str(observation.manifest_path),
                input_sha256=observation.manifest_sha256,
                receiver_id=receiver_id,
                priority=4,
                estimated_cost=0.12,
                parameters={**common, "tdoa_s": tdoa[receiver_index].tolist()},
            )
        )

    schedule = PhysicalTaskScheduler(
        observation.manifest_path,
        output,
        device="cpu",
        expected_sha256=observation.manifest_sha256,
    ).run(contracts)
    verification = verify_persistent_physical_run(output)
    errors: dict[str, list[float]] = {"toa": [], "tdoa": []}
    residuals: dict[str, list[float]] = {"toa": [], "tdoa": []}
    for row in schedule["results"]:
        if row["status"] != "succeeded":
            continue
        method = "toa" if row["task_type"] == "localization_toa" else "tdoa"
        metrics = row.get("metrics", {})
        if metrics.get("position_error_m") is not None:
            errors[method].append(float(metrics["position_error_m"]))
        if metrics.get("residual_rms_m") is not None:
            residuals[method].append(float(metrics["residual_rms_m"]))

    def summary(values: list[float]) -> dict[str, Any]:
        return {
            "count": len(values),
            "mean_m": float(np.mean(values)) if values else None,
            "max_m": float(np.max(values)) if values else None,
            "values_m": values,
        }

    result: dict[str, Any] = {
        "schema_id": "deeptelecom-live-sionna-toa-tdoa-v1",
        "manifest": str(observation.manifest_path),
        "manifest_sha256": observation.manifest_sha256,
        "schedule": str(output / "schedule.json"),
        "output": str(output),
        "synthetic_timing_observations": False,
        "observation_source": "live_sionna_path_delays",
        "anchor_positions_m": anchors.tolist(),
        "anchor_count": int(len(anchors)),
        "receiver_count": int(len(observation.receivers)),
        "toa_s": toa.tolist(),
        "tdoa_s": tdoa.tolist(),
        "toa": summary(errors["toa"]),
        "tdoa": summary(errors["tdoa"]),
        "residual_rms": {
            "toa": summary(residuals["toa"]),
            "tdoa": summary(residuals["tdoa"]),
        },
        "succeeded": verification["succeeded"],
        "failed": verification["failed"],
        "rollback_verified": verification["rollback_verified"],
        "verification": verification,
        "interpretation": (
            "TOA and TDOA measurements are earliest live Sionna path delays. "
            "Position error uses the simulated receiver coordinates as a diagnostic label."
        ),
    }
    output.joinpath("localization.json").write_text(
        json.dumps(_jsonable(result), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    lines = [
        "# Live four-base-station TOA/TDOA localization",
        "",
        f"- Manifest: `{observation.manifest_path}`",
        f"- Timing source: live Sionna earliest path delays",
        f"- Anchors: {len(anchors)}",
        f"- Receivers: {len(observation.receivers)}",
        f"- TOA mean/max position error: {result['toa']['mean_m']:.6g} / {result['toa']['max_m']:.6g} m",
        f"- TDOA mean/max position error: {result['tdoa']['mean_m']:.6g} / {result['tdoa']['max_m']:.6g} m",
        f"- TOA mean residual: {result['residual_rms']['toa']['mean_m']:.6g} m",
        f"- TDOA mean residual: {result['residual_rms']['tdoa']['mean_m']:.6g} m",
        "",
        "The position error is a simulation diagnostic against `rx_m`. The timing arrays are live Sionna outputs, while the current estimator is a deterministic nonlinear least-squares baseline.",
    ]
    output.joinpath("localization.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return result
