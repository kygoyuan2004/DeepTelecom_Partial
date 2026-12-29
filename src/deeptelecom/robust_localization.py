"""Robust timing-localization experiments on a live Sionna manifest.

The experiment keeps the live earliest-path delays as the clean reference and
constructs a controlled impaired observation.  For selected links, the second
path stored by the Sionna worker is used as the NLOS arrival and an optional
excess delay is added.  Receiver clock offsets and Gaussian timing noise are
then applied before comparing ordinary and robust nonlinear least squares.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .localization_flow import C_M_S
from .physical_task import (
    PhysicalObservation,
    PhysicalTaskContract,
    PhysicalTaskScheduler,
    verify_persistent_physical_run,
)


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _second_path_delays(observation: PhysicalObservation) -> tuple[np.ndarray, np.ndarray]:
    """Read the second Sionna path for every receiver-transmitter link."""
    root = observation.manifest_path.parent / "artifacts"
    shape = (len(observation.receivers), len(observation.transmitters))
    second = np.full(shape, np.nan, dtype=float)
    available = np.zeros(shape, dtype=bool)
    for r in range(shape[0]):
        for t in range(shape[1]):
            path = root / f"rx{r:03d}_tx{t:03d}.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as archive:
                delays = np.asarray(archive.get("path_delays_s", []), dtype=float).reshape(-1)
            if delays.size >= 2 and np.isfinite(delays[1]):
                second[r, t] = float(delays[1])
                available[r, t] = True
    return second, available


def _nlos_mask(shape: tuple[int, int], fraction: float, rng: np.random.Generator) -> np.ndarray:
    if fraction <= 0:
        return np.zeros(shape, dtype=bool)
    mask = rng.random(shape) < fraction
    # Keep the experiment informative even for a small link count.
    for row in range(shape[0]):
        if not mask[row].any():
            mask[row, int(rng.integers(0, shape[1]))] = True
    return mask


def _contracts(
    observation: PhysicalObservation,
    toa: np.ndarray,
    tdoa: np.ndarray,
    out: Path,
    *,
    robust_loss: str,
    robust_f_scale_m: float,
    source: str,
) -> dict[str, Any]:
    anchors = np.asarray(observation.arrays["tx_m"], dtype=float)
    common = {
        "anchor_positions_m": anchors.tolist(),
        "dimension": 2,
        "height_prior_m": 1.5,
        "c_m_s": C_M_S,
        "robust_loss": robust_loss,
        "robust_f_scale_m": robust_f_scale_m,
        "observation_source": source,
    }
    contracts: list[PhysicalTaskContract] = []
    for r, receiver_id in enumerate(observation.receivers):
        contracts.extend(
            [
                PhysicalTaskContract(
                    task_id=f"toa-{receiver_id}",
                    task_type="localization_toa",
                    agent_role="localization_agent",
                    input_manifest=str(observation.manifest_path),
                    input_sha256=observation.manifest_sha256,
                    receiver_id=receiver_id,
                    priority=4,
                    estimated_cost=0.12,
                    parameters={**common, "toa_s": toa[r].tolist()},
                ),
                PhysicalTaskContract(
                    task_id=f"tdoa-{receiver_id}",
                    task_type="localization_tdoa",
                    agent_role="localization_agent",
                    input_manifest=str(observation.manifest_path),
                    input_sha256=observation.manifest_sha256,
                    receiver_id=receiver_id,
                    priority=4,
                    estimated_cost=0.12,
                    parameters={
                        **common,
                        "tdoa_s": tdoa[r].tolist(),
                        "reference_anchor": 0,
                    },
                ),
            ]
        )
    schedule = PhysicalTaskScheduler(
        observation.manifest_path,
        out,
        device="cpu",
        expected_sha256=observation.manifest_sha256,
    ).run(contracts)
    verification = verify_persistent_physical_run(out)
    summary: dict[str, Any] = {
        "output": str(out),
        "run_id": schedule["run_id"],
        "verification": verification,
        "methods": {},
    }
    for task_type, name in (("localization_toa", "toa"), ("localization_tdoa", "tdoa")):
        rows = [
            row for row in schedule["results"] if row["task_type"] == task_type and row["status"] == "succeeded"
        ]
        errors = [float(row["metrics"]["position_error_m"]) for row in rows]
        residuals = [float(row["metrics"]["residual_rms_m"]) for row in rows]
        summary["methods"][name] = {
            "count": len(rows),
            "mean_error_m": float(np.mean(errors)) if errors else None,
            "max_error_m": float(np.max(errors)) if errors else None,
            "errors_m": errors,
            "mean_residual_m": float(np.mean(residuals)) if residuals else None,
            "solver_losses": sorted({row["metrics"].get("solver_loss") for row in rows}),
        }
    return summary


def run_robust_timing_experiment(
    manifest: str | Path,
    out: str | Path,
    *,
    noise_std_s: float = 1.0e-9,
    clock_bias_ns: float = 35.0,
    nlos_fraction: float = 0.25,
    nlos_extra_ns: float = 120.0,
    robust_loss: str = "cauchy",
    robust_f_scale_m: float = 0.2,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compare clean, impaired linear and impaired robust timing estimates."""
    manifest_path = Path(manifest).expanduser().resolve()
    root = Path(out).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(root)
    if noise_std_s < 0 or clock_bias_ns < -1e6 or clock_bias_ns > 1e6:
        raise ValueError("invalid noise or clock bias")
    if not 0 <= nlos_fraction <= 1:
        raise ValueError("nlos_fraction must be in [0, 1]")
    if nlos_extra_ns < 0 or robust_f_scale_m <= 0:
        raise ValueError("NLOS excess delay must be nonnegative and robust scale positive")
    observation = PhysicalObservation.from_manifest(manifest_path)
    toa_clean = np.asarray(observation.arrays["toa_s"], dtype=float)
    tdoa_clean = np.asarray(observation.arrays["tdoa_s"], dtype=float)
    second, second_available = _second_path_delays(observation)
    rng = np.random.default_rng(seed)
    nlos = _nlos_mask(toa_clean.shape, nlos_fraction, rng) & second_available
    if not nlos.any():
        raise ValueError("the live Sionna artifacts contain no usable second paths for NLOS")
    measured = toa_clean.copy()
    measured[nlos] = second[nlos] + nlos_extra_ns * 1e-9
    measured += rng.normal(0.0, noise_std_s, size=measured.shape)
    measured += ((clock_bias_ns + 5.0 * np.arange(measured.shape[0])) * 1e-9)[:, None]
    measured_tdoa = measured - measured[:, :1]
    root.mkdir(parents=True, exist_ok=True)

    clean = _contracts(
        observation,
        toa_clean,
        tdoa_clean,
        root / "clean",
        robust_loss="linear",
        robust_f_scale_m=robust_f_scale_m,
        source="live_sionna_earliest_path",
    )
    impaired_linear = _contracts(
        observation,
        measured,
        measured_tdoa,
        root / "impaired_linear",
        robust_loss="linear",
        robust_f_scale_m=robust_f_scale_m,
        source="live_sionna_second_path_nlos_with_clock_noise",
    )
    impaired_robust = _contracts(
        observation,
        measured,
        measured_tdoa,
        root / "impaired_robust",
        robust_loss=robust_loss,
        robust_f_scale_m=robust_f_scale_m,
        source="live_sionna_second_path_nlos_with_clock_noise",
    )
    result: dict[str, Any] = {
        "schema_id": "deeptelecom-live-sionna-robust-toa-tdoa-v1",
        "manifest": str(observation.manifest_path),
        "manifest_sha256": observation.manifest_sha256,
        "output": str(root),
        "synthetic_timing_observations": False,
        "observation_source": "live_sionna_second_path_nlos_with_clock_noise",
        "seed": seed,
        "noise_std_s": noise_std_s,
        "clock_bias_ns": clock_bias_ns,
        "nlos_fraction_requested": nlos_fraction,
        "nlos_extra_ns": nlos_extra_ns,
        "robust_loss": robust_loss,
        "robust_f_scale_m": robust_f_scale_m,
        "nlos_links": [
            {
                "receiver_id": observation.receivers[r],
                "transmitter_id": observation.transmitters[t],
                "second_path_excess_ns": float((second[r, t] - toa_clean[r, t]) * 1e9),
            }
            for r, t in zip(*np.where(nlos), strict=True)
        ],
        "clean": clean,
        "impaired_linear": impaired_linear,
        "impaired_robust": impaired_robust,
        "comparison": {},
    }
    for method in ("toa", "tdoa"):
        linear = impaired_linear["methods"][method]["mean_error_m"]
        robust = impaired_robust["methods"][method]["mean_error_m"]
        clean_error = clean["methods"][method]["mean_error_m"]
        result["comparison"][method] = {
            "clean_mean_error_m": clean_error,
            "impaired_linear_mean_error_m": linear,
            "impaired_robust_mean_error_m": robust,
            "robust_improvement_m": float(linear - robust),
            "robust_improvement_ratio": float((linear - robust) / max(linear, np.finfo(float).tiny)),
        }
    (root / "experiment.json").write_text(
        json.dumps(_plain(result), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    report = [
        "# Robust live-Sionna TOA/TDOA experiment",
        "",
        f"- Timing noise RMS: {noise_std_s:.3g} s",
        f"- Receiver clock bias: {clock_bias_ns:.3g} ns plus 5 ns per receiver",
        f"- NLOS links: {len(result['nlos_links'])} of {toa_clean.size}",
        f"- NLOS extra delay: {nlos_extra_ns:.3g} ns",
        f"- Robust solver: {robust_loss}, scale {robust_f_scale_m:.3g} m",
        "",
        "| Method | Clean mean error (m) | Impaired linear (m) | Impaired robust (m) | Improvement (m) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in ("toa", "tdoa"):
        row = result["comparison"][method]
        report.append(
            f"| {method.upper()} | {row['clean_mean_error_m']:.6g} | "
            f"{row['impaired_linear_mean_error_m']:.6g} | "
            f"{row['impaired_robust_mean_error_m']:.6g} | "
            f"{row['robust_improvement_m']:.6g} |"
        )
    report.extend(
        [
            "",
            "NLOS observations use the second path delay saved by the live Sionna worker, with a configurable positive excess delay. Clock bias is common to the anchors of each receiver and is estimated by TOA, while TDOA removes the common clock bias by differencing against anchor zero.",
            "The receiver coordinates in the live manifest are used as simulation diagnostic labels. This experiment validates robustness under controlled impairments and is not a field accuracy claim.",
        ]
    )
    (root / "experiment.md").write_text("\n".join(report) + "\n", encoding="utf8")
    return result
