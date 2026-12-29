"""Unified, auditable physical-layer task contracts and adapters.

The module keeps agent planning separate from physical computation.  Agents
submit a ``physical-task-v1`` contract, the gateway allocates a worker, and a
deterministic adapter produces a small result artifact with input and output
hashes.  The first adapters are intentionally conservative baselines for
channel estimation, localization, and multi-transmitter beamforming.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from .agentic_gateway import (
    TaskRequest,
    allocate_tasks,
    apply_allocation,
    gateway_state_from_manifest,
    rollback_allocation,
)
from .base import Strict
from .bundle import hash_file
from .joint_artifacts import emit_json
from .scenes import canonical


Hex = str
_TASK_TYPES = (
    "channel_estimation",
    "localization",
    "beamforming",
    "signal_recovery",
    "ber_estimation",
    "cir_diagnostics",
    "ofdm_diagnostics",
    "mimo_csi",
    "localization_toa",
    "localization_tdoa",
)
_DEFAULT_TASK_TYPES = ("channel_estimation", "localization", "beamforming")
_ROLE_FOR_TASK = {
    "channel_estimation": "channel_agent",
    "localization": "localization_agent",
    "beamforming": "beamforming_agent",
    "signal_recovery": "signal_agent",
    "ber_estimation": "signal_agent",
    "cir_diagnostics": "channel_agent",
    "ofdm_diagnostics": "signal_agent",
    "mimo_csi": "channel_agent",
    "localization_toa": "localization_agent",
    "localization_tdoa": "localization_agent",
}
_CAPABILITIES = frozenset(
    {"record_iq", "recover_iq", "estimate_channel", *_TASK_TYPES}
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def _finite_number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


class PhysicalTaskContract(Strict):
    """A single agent proposal bound to one signal-channel manifest."""

    schema_id: Literal["physical-task-v1"] = "physical-task-v1"
    task_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    task_type: Literal[
        "channel_estimation",
        "localization",
        "beamforming",
        "signal_recovery",
        "ber_estimation",
        "cir_diagnostics",
        "ofdm_diagnostics",
        "mimo_csi",
        "localization_toa",
        "localization_tdoa",
    ]
    agent_role: Literal["channel_agent", "localization_agent", "beamforming_agent", "signal_agent"]
    input_manifest: str = Field(min_length=1, max_length=4096)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    receiver_id: str = Field(min_length=1, max_length=128)
    priority: int = Field(default=0, ge=-(2**53), le=2**53)
    min_quality_db: float = -10.0
    max_latency_ms: float = Field(default=1000.0, gt=0)
    estimated_cost: float = Field(default=0.1, gt=0, le=1)
    exclusive: bool = False
    allow_evm_proxy: bool = True
    device: Literal["cpu", "gpu"] = "cpu"
    parent_pin: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _role_matches_task(self):
        if _ROLE_FOR_TASK[self.task_type] != self.agent_role:
            raise ValueError("agent_role does not match task_type")
        _finite_number(self.min_quality_db, "min_quality_db")
        return self


class PhysicalTaskResult(Strict):
    """A task receipt that can be checked without rerunning the solver."""

    schema_id: Literal["physical-task-result-v1"] = "physical-task-result-v1"
    task_id: str
    task_type: Literal[
        "channel_estimation",
        "localization",
        "beamforming",
        "signal_recovery",
        "ber_estimation",
        "cir_diagnostics",
        "ofdm_diagnostics",
        "mimo_csi",
        "localization_toa",
        "localization_tdoa",
    ]
    agent_role: Literal["channel_agent", "localization_agent", "beamforming_agent", "signal_agent"]
    status: Literal["succeeded", "rejected", "failed"]
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    result_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_path: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    assignment: dict[str, Any] = Field(default_factory=dict)
    artifact_paths: list[str] = Field(default_factory=list)
    physical_validation: Literal["unvalidated", "calibrated", "externally_validated"] = (
        "unvalidated"
    )
    error: str | None = None


@dataclass(frozen=True)
class PhysicalObservation:
    """Read-only view of one signal-channel run."""

    manifest_path: Path
    data_path: Path
    manifest_sha256: str
    data_sha256: str
    manifest: dict[str, Any]
    arrays: dict[str, np.ndarray]

    @classmethod
    def from_manifest(cls, path: str | Path, *, expected_sha256: str | None = None):
        manifest_path = Path(path).expanduser().resolve()
        if manifest_path.is_dir():
            manifest_path = manifest_path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest_bytes = manifest_path.read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if expected_sha256 is not None and expected_sha256 != manifest_sha256:
            raise ValueError("physical task input manifest hash mismatch")
        try:
            manifest = json.loads(manifest_bytes.decode("utf8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid signal-channel manifest") from exc
        if manifest.get("schema_version") != "deeptelecom-signal-channel-v0":
            raise ValueError("physical tasks require a signal-channel-v0 manifest")
        propagation = manifest.get("propagation", {})
        waveforms = manifest.get("waveforms", {})
        if not propagation.get("live_sionna_rt", False):
            raise ValueError("physical tasks require live_sionna_rt=true")
        if not waveforms.get("independent_mat_files", False):
            raise ValueError("physical tasks require independent MAT waveform evidence")
        data_path = manifest_path.parent / "data.npz"
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        data_sha256 = _sha256(data_path)
        declared = manifest.get("data_sha256")
        if declared and declared != data_sha256:
            raise ValueError("signal data does not match its manifest")
        with np.load(data_path, allow_pickle=False) as archive:
            arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
        for key, array in arrays.items():
            if array.dtype.kind == "O" or not np.isfinite(array).all():
                raise ValueError(f"invalid physical task array {key}")
        scene = manifest.get("scene", {})
        if not scene.get("transmitters") or not scene.get("receivers"):
            raise ValueError("signal manifest has no transmitter or receiver identities")
        return cls(manifest_path, data_path, manifest_sha256, data_sha256, manifest, arrays)

    @property
    def receivers(self) -> list[str]:
        return list(self.manifest["scene"]["receivers"])

    @property
    def transmitters(self) -> list[str]:
        return list(self.manifest["scene"]["transmitters"])

    def receiver_index(self, receiver_id: str) -> int:
        try:
            return self.receivers.index(receiver_id)
        except ValueError as exc:
            raise ValueError(f"unknown receiver_id {receiver_id}") from exc


def _require_receiver(obs: PhysicalObservation, contract: PhysicalTaskContract) -> int:
    return obs.receiver_index(contract.receiver_id)


def _estimated_channel(obs: PhysicalObservation, parameters: dict[str, Any]):
    estimated = obs.arrays.get("estimated_taps_sqrt_mw")
    if estimated is None:
        estimated = obs.arrays.get("taps")
        if estimated is None:
            raise ValueError("signal run has no tap observation")
        method = "reference_taps_fallback"
    else:
        method = "pilot_recovered_taps"
    nfft = int(parameters.get("nfft", obs.arrays.get("ideal_cfr", np.empty((1, 1, 512))).shape[-1]))
    if nfft < 8 or nfft > 8192:
        raise ValueError("nfft must be in [8, 8192]")
    cfr = np.fft.fftshift(np.fft.fft(estimated, n=nfft, axis=-1), axes=-1)
    return np.asarray(estimated), cfr, method, nfft


def _nmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    denominator = float(np.sum(np.abs(truth) ** 2))
    return float(np.sum(np.abs(estimate - truth) ** 2) / max(denominator, np.finfo(float).tiny))


class ChannelEstimationAdapter:
    task_type = "channel_estimation"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        taps, cfr, method, nfft = _estimated_channel(obs, contract.parameters)
        target_taps = taps[receiver]
        target_cfr = cfr[receiver]
        metrics: dict[str, Any] = {
            "method": method,
            "receiver_id": contract.receiver_id,
            "num_transmitters": int(target_taps.shape[0]),
            "num_taps": int(target_taps.shape[-1]),
            "num_subcarriers": nfft,
        }
        truth_taps = obs.arrays.get("taps")
        if truth_taps is not None:
            metrics["tap_nmse"] = _nmse(target_taps, truth_taps[receiver])
        truth_cfr = obs.arrays.get("fir_cfr")
        if truth_cfr is not None and truth_cfr.shape[-1] == nfft:
            metrics["cfr_nmse"] = _nmse(target_cfr, truth_cfr[receiver])
        artifact = out / "channel_estimation.npz"
        np.savez_compressed(
            artifact,
            receiver_id=np.asarray(contract.receiver_id),
            transmitter_ids=np.asarray(obs.transmitters),
            estimated_taps=target_taps,
            estimated_cfr=target_cfr,
            frequency_offset_hz=np.asarray(
                obs.arrays.get("frequency_offset_hz", np.arange(nfft))
            ),
        )
        return metrics, [artifact]


class LocalizationAdapter:
    task_type = "localization"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        tx_positions = np.asarray(obs.arrays.get("tx_m"), dtype=float)
        rx_positions = np.asarray(obs.arrays.get("rx_m"), dtype=float)
        if tx_positions.shape != (len(obs.transmitters), 3) or rx_positions.shape != (
            len(obs.receivers),
            3,
        ):
            raise ValueError("localization requires tx_m and rx_m coordinates")
        contribution = obs.arrays.get("contribution_sqrt_mw")
        if contribution is not None and contribution.ndim == 3:
            powers = np.mean(np.abs(contribution[receiver]) ** 2, axis=-1)
        else:
            _, cfr, _, _ = _estimated_channel(obs, contract.parameters)
            powers = np.mean(np.abs(cfr[receiver]) ** 2, axis=-1)
        exponent = _finite_number(contract.parameters.get("weight_exponent", 1.0), "weight_exponent")
        if exponent <= 0 or exponent > 4:
            raise ValueError("weight_exponent must be in (0, 4]")
        weights = np.power(np.maximum(powers, np.finfo(float).tiny), exponent)
        weights = weights / max(float(weights.sum()), np.finfo(float).tiny)
        method = str(contract.parameters.get("method", "auto"))
        if method == "auto":
            timing_valid = obs.arrays.get("toa_valid")
            if (
                len(tx_positions) >= 3
                and obs.arrays.get("toa_s") is not None
                and timing_valid is not None
                and bool(np.asarray(timing_valid[receiver]).all())
            ):
                method = "toa"
            elif (
                len(tx_positions) >= 3
                and obs.arrays.get("tdoa_s") is not None
                and timing_valid is not None
                and bool(np.asarray(timing_valid[receiver]).all())
            ):
                method = "tdoa"
            else:
                method = "power_centroid"
        if method == "toa":
            timing_contract = contract.model_copy(
                update={"task_type": "localization_toa", "parameters": {**contract.parameters, "dimension": 2}}
            )
            return ToaLocalizationAdapter.run(obs, timing_contract, out)
        if method == "tdoa":
            timing_contract = contract.model_copy(
                update={"task_type": "localization_tdoa", "parameters": {**contract.parameters, "dimension": 2}}
            )
            return TdoaLocalizationAdapter.run(obs, timing_contract, out)
        range_estimates = None
        range_residuals = None
        condition_number = None
        height_prior = None
        if method == "hybrid_geometry":
            # Convert received power into a free-space range prior, then fit a
            # position to all anchor ranges.  This is a calibrated baseline,
            # not a claim that multipath power is an exact range measurement.
            from scipy.optimize import least_squares

            frequency = float(np.asarray(obs.arrays.get("frequency_hz", 3.5e9)).reshape(-1)[0])
            if frequency <= 0:
                raise ValueError("frequency_hz must be positive for geometry localization")
            wavelength = 299_792_458.0 / frequency
            tx_power_dbm = np.asarray(obs.arrays.get("tx_power_dbm", np.zeros(len(tx_positions))))
            tx_power_mw = np.power(10.0, tx_power_dbm / 10.0)
            range_estimates = wavelength / (4.0 * np.pi) * np.sqrt(
                tx_power_mw / np.maximum(powers, np.finfo(float).tiny)
            )
            range_bias_db = _finite_number(
                contract.parameters.get("range_bias_db", 0.0), "range_bias_db"
            )
            if abs(range_bias_db) > 20:
                raise ValueError("range_bias_db must be in [-20, 20]")
            range_estimates *= 10.0 ** (range_bias_db / 20.0)
            height_prior = _finite_number(
                contract.parameters.get("height_prior_m", 1.5), "height_prior_m"
            )
            centroid_xy = np.sum(weights[:, None] * tx_positions[:, :2], axis=0)
            starts = [centroid_xy, np.mean(tx_positions[:, :2], axis=0)]
            starts.extend(tx_positions[:, :2])
            solutions = []
            for start in starts:
                def residual(xy):
                    point = np.column_stack(
                        [
                            np.full(len(tx_positions), xy[0]),
                            np.full(len(tx_positions), xy[1]),
                            np.full(len(tx_positions), height_prior),
                        ]
                    )
                    return np.linalg.norm(point - tx_positions, axis=1) - range_estimates

                fit = least_squares(residual, start, max_nfev=256)
                solutions.append(fit)
            fit = min(
                solutions,
                key=lambda item: (
                    float(np.sum(item.fun**2)),
                    float(np.linalg.norm(item.x - centroid_xy)),
                ),
            )
            estimate = np.asarray([fit.x[0], fit.x[1], height_prior], dtype=float)
            range_residuals = np.asarray(fit.fun, dtype=float)
            singular = np.linalg.svd(np.asarray(fit.jac), compute_uv=False)
            condition_number = float(singular[0] / max(singular[-1], np.finfo(float).tiny))
            method_name = "hybrid_range_geometry"
        elif method == "power_centroid":
            estimate = np.sum(weights[:, None] * tx_positions, axis=0)
            method_name = "received_power_weighted_centroid"
        else:
            raise ValueError("unknown localization method")
        error = float(np.linalg.norm(estimate - rx_positions[receiver]))
        uncertainty = float(
            np.sqrt(np.sum(weights * np.sum((tx_positions - estimate) ** 2, axis=1)))
        )
        metrics = {
            "method": method_name,
            "receiver_id": contract.receiver_id,
            "anchor_count": int(len(tx_positions)),
            "estimated_position_m": estimate.tolist(),
            "position_error_m": error,
            "uncertainty_radius_m": uncertainty,
            "weights": weights.tolist(),
            "label_source": "rx_m_for_simulation_diagnostic",
            "identifiability": (
                "underdetermined_3d" if len(tx_positions) < 3 else "geometry_checked"
            ),
        }
        if range_estimates is not None:
            geometry_warning = (
                "underdetermined_3d" if len(tx_positions) < 3 else
                "ill_conditioned" if condition_number is not None and condition_number > 1e4 else
                "geometry_conditioned"
            )
            metrics.update(
                {
                    "range_estimates_m": range_estimates.tolist(),
                    "range_residuals_m": range_residuals.tolist(),
                    "range_residual_rms_m": float(np.sqrt(np.mean(range_residuals**2))),
                    "height_prior_m": height_prior,
                    "geometry_condition_number": condition_number,
                    "geometry_warning": geometry_warning,
                }
            )
        artifact = out / "localization.npz"
        np.savez_compressed(
            artifact,
            receiver_id=np.asarray(contract.receiver_id),
            estimated_position_m=estimate,
            anchor_positions_m=tx_positions,
            anchor_weights=weights,
            range_estimates_m=np.asarray(
                range_estimates if range_estimates is not None else np.zeros(len(tx_positions))
            ),
            range_residuals_m=np.asarray(
                range_residuals if range_residuals is not None else np.zeros(len(tx_positions))
            ),
        )
        return metrics, [artifact]


def _localization_measurements(
    obs: PhysicalObservation, contract: PhysicalTaskContract, key: str
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Load a receiver's anchor positions and timing measurements.

    Contract parameters take precedence so a benchmark can bind an explicit
    multi-base-station layout without rewriting the live signal manifest.  A
    future live Sionna run can leave both arrays in ``data.npz`` instead.
    """

    receiver = _require_receiver(obs, contract)
    positions = np.asarray(
        contract.parameters.get("anchor_positions_m", obs.arrays.get("tx_m")), dtype=float
    )
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("timing localization requires anchor_positions_m with shape [N,3]")
    raw = contract.parameters.get(key, obs.arrays.get(key))
    if raw is None:
        raise ValueError(f"timing localization requires {key}")
    values = np.asarray(raw, dtype=float)
    if values.ndim == 2:
        if receiver >= values.shape[0]:
            raise ValueError("timing measurement has no requested receiver row")
        values = values[receiver]
    if values.ndim != 1 or values.shape[0] != positions.shape[0]:
        raise ValueError(f"{key} must contain one value per anchor")
    if not np.isfinite(values).all():
        raise ValueError(f"{key} contains non-finite values")
    if key in ("toa_s", "tdoa_s") and key not in contract.parameters:
        valid = np.asarray(obs.arrays.get("toa_valid"), dtype=bool)
        if valid.ndim == 2 and receiver < valid.shape[0]:
            valid = valid[receiver]
        if valid.shape != values.shape or not valid.all():
            raise ValueError("timing localization requires valid timing observations for every anchor")
    dimension = int(contract.parameters.get("dimension", 2))
    if dimension not in (2, 3):
        raise ValueError("timing localization dimension must be 2 or 3")
    height = _finite_number(contract.parameters.get("height_prior_m", 1.5), "height_prior_m")
    return positions, values, dimension, height


def _timing_result_metrics(
    obs: PhysicalObservation,
    contract: PhysicalTaskContract,
    estimate: np.ndarray,
    residual_m: np.ndarray,
    *,
    method: str,
    anchor_positions: np.ndarray,
    dimension: int,
    clock_bias_s: float | None = None,
) -> dict[str, Any]:
    rx_positions = np.asarray(obs.arrays.get("rx_m"), dtype=float)
    error = None
    if rx_positions.ndim == 2 and _require_receiver(obs, contract) < len(rx_positions):
        error = float(np.linalg.norm(estimate - rx_positions[_require_receiver(obs, contract)]))
    required_anchors = dimension + 1
    metrics: dict[str, Any] = {
        "method": method,
        "receiver_id": contract.receiver_id,
        "anchor_count": int(anchor_positions.shape[0]),
        "dimension": dimension,
        "estimated_position_m": estimate.tolist(),
        "residual_rms_m": float(np.sqrt(np.mean(np.asarray(residual_m) ** 2))),
        "position_error_m": error,
        "identifiability": "well_determined"
        if anchor_positions.shape[0] >= required_anchors
        else "underdetermined",
        "measurement_source": contract.parameters.get(
            "observation_source", "signal_manifest"
        ),
    }
    if clock_bias_s is not None:
        metrics["clock_bias_s"] = float(clock_bias_s)
    return metrics


def _timing_solver_options(contract: PhysicalTaskContract) -> tuple[str, float]:
    """Read a bounded SciPy least-squares loss from a timing contract."""
    loss = str(contract.parameters.get("robust_loss", "linear"))
    if loss not in {"linear", "soft_l1", "huber", "cauchy", "arctan"}:
        raise ValueError("robust_loss must be linear, soft_l1, huber, cauchy or arctan")
    f_scale = _finite_number(contract.parameters.get("robust_f_scale_m", 1.0), "robust_f_scale_m")
    if f_scale <= 0:
        raise ValueError("robust_f_scale_m must be positive")
    return loss, f_scale


class ToaLocalizationAdapter:
    """Nonlinear least-squares TOA localization with an estimated clock bias."""

    task_type = "localization_toa"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        from scipy.optimize import least_squares

        positions, toa, dimension, height = _localization_measurements(obs, contract, "toa_s")
        c_m_s = _finite_number(contract.parameters.get("c_m_s", 299_792_458.0), "c_m_s")
        if c_m_s <= 0:
            raise ValueError("c_m_s must be positive")
        loss, f_scale = _timing_solver_options(contract)
        estimate_clock = bool(contract.parameters.get("estimate_clock_bias", True))
        centroid = np.mean(positions[:, :2], axis=0)
        if dimension == 2:
            start_position = np.array([centroid[0], centroid[1]], dtype=float)
        else:
            start_position = np.mean(positions, axis=0)
        start_point = (
            np.array([start_position[0], start_position[1], height], dtype=float)
            if dimension == 2
            else start_position
        )
        start_ranges = np.linalg.norm(positions - start_point, axis=1)
        start_bias = float(np.mean(toa - start_ranges / c_m_s))
        x0 = np.concatenate([start_point[:dimension], [start_bias]]) if estimate_clock else start_point[:dimension]

        def point(x):
            if dimension == 2:
                return np.array([x[0], x[1], height], dtype=float)
            return np.asarray(x[:3], dtype=float)

        def residual(x):
            p = point(x)
            bias = float(x[-1]) if estimate_clock else 0.0
            return (np.linalg.norm(positions - p, axis=1) / c_m_s + bias - toa) * c_m_s

        fit = least_squares(
            residual,
            x0,
            loss=loss,
            f_scale=f_scale,
            max_nfev=512,
            xtol=1e-14,
            ftol=1e-14,
            gtol=1e-14,
        )
        estimate = point(fit.x)
        residual_m = residual(fit.x)
        metrics = _timing_result_metrics(
            obs,
            contract,
            estimate,
            residual_m,
            method="toa_nonlinear_least_squares" if loss == "linear" else f"toa_robust_{loss}",
            anchor_positions=positions,
            dimension=dimension,
            clock_bias_s=float(fit.x[-1]) if estimate_clock else None,
        )
        metrics.update(
            {
                "speed_of_light_m_s": c_m_s,
                "estimate_clock_bias": estimate_clock,
                "solver_loss": loss,
                "robust_f_scale_m": f_scale,
            }
        )
        artifact = out / "localization_toa.json"
        artifact.write_text(json.dumps(_plain(metrics), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        return metrics, [artifact]


class TdoaLocalizationAdapter:
    """TDOA multilateration with a reference anchor and no clock parameter."""

    task_type = "localization_tdoa"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        from scipy.optimize import least_squares

        positions, tdoa, dimension, height = _localization_measurements(obs, contract, "tdoa_s")
        c_m_s = _finite_number(contract.parameters.get("c_m_s", 299_792_458.0), "c_m_s")
        if c_m_s <= 0:
            raise ValueError("c_m_s must be positive")
        loss, f_scale = _timing_solver_options(contract)
        reference = int(contract.parameters.get("reference_anchor", 0))
        if reference < 0 or reference >= len(positions):
            raise ValueError("reference_anchor is outside the anchor list")
        if tdoa.size == len(positions):
            indices = np.asarray([i for i in range(len(positions)) if i != reference], dtype=int)
            measured = tdoa[indices]
        elif tdoa.size == len(positions) - 1:
            indices = np.asarray([i for i in range(len(positions)) if i != reference], dtype=int)
            measured = tdoa
        else:
            raise ValueError("tdoa_s must contain N or N-1 values")
        centroid = np.mean(positions[:, :2], axis=0)
        start = np.array([centroid[0], centroid[1], height], dtype=float) if dimension == 2 else np.mean(positions, axis=0)

        def point(x):
            return np.array([x[0], x[1], height], dtype=float) if dimension == 2 else np.asarray(x[:3], dtype=float)

        def residual(x):
            p = point(x)
            distances = np.linalg.norm(positions - p, axis=1)
            return (distances[indices] - distances[reference]) - c_m_s * measured

        fit = least_squares(
            residual,
            start[:dimension],
            loss=loss,
            f_scale=f_scale,
            max_nfev=512,
            xtol=1e-14,
            ftol=1e-14,
            gtol=1e-14,
        )
        estimate = point(fit.x)
        residual_m = residual(fit.x)
        metrics = _timing_result_metrics(
            obs,
            contract,
            estimate,
            residual_m,
            method="tdoa_reference_nonlinear_least_squares"
            if loss == "linear"
            else f"tdoa_robust_{loss}",
            anchor_positions=positions,
            dimension=dimension,
        )
        metrics.update(
            {
                "speed_of_light_m_s": c_m_s,
                "reference_anchor": reference,
                "solver_loss": loss,
                "robust_f_scale_m": f_scale,
            }
        )
        artifact = out / "localization_tdoa.json"
        artifact.write_text(json.dumps(_plain(metrics), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        return metrics, [artifact]


class BeamformingAdapter:
    task_type = "beamforming"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        _, cfr, method, nfft = _estimated_channel(obs, contract.parameters)
        h = cfr[receiver]
        h_reference = np.mean(h, axis=-1)
        norm = float(np.linalg.norm(h_reference))
        if norm <= np.finfo(float).tiny:
            raise ValueError("channel has no usable beamforming gain")
        power_budget = _finite_number(contract.parameters.get("power_budget", 1.0), "power_budget")
        if power_budget <= 0:
            raise ValueError("power_budget must be positive")
        weights = np.conj(h_reference) / norm * math.sqrt(power_budget)
        effective = np.einsum("tf,t->f", h, weights)
        baseline = np.max(np.abs(h) ** 2, axis=0)
        baseline_power = float(np.mean(baseline))
        beam_power = float(np.mean(np.abs(effective) ** 2))
        metrics: dict[str, Any] = {
            "method": "wideband_max_ratio_transmission",
            "channel_source": method,
            "receiver_id": contract.receiver_id,
            "num_transmitters": int(h.shape[0]),
            "num_subcarriers": nfft,
            "weights_norm": float(np.linalg.norm(weights)),
            "beam_power": beam_power,
            "best_single_transmitter_power": baseline_power,
            "beamforming_gain_db": float(
                10 * np.log10(max(beam_power, np.finfo(float).tiny) / max(baseline_power, np.finfo(float).tiny))
            ),
            "weights_real": weights.real.tolist(),
            "weights_imag": weights.imag.tolist(),
        }
        truth = obs.arrays.get("ideal_cfr")
        if truth is not None and truth.shape[-1] == nfft:
            ideal = truth[receiver]
            ideal_ref = np.mean(ideal, axis=-1)
            ideal_w = np.conj(ideal_ref) / max(float(np.linalg.norm(ideal_ref)), np.finfo(float).tiny)
            metrics["ideal_reference_gain_db"] = float(
                10
                * np.log10(
                    max(
                        float(np.mean(np.abs(np.einsum("tf,t->f", ideal, ideal_w)) ** 2)),
                        np.finfo(float).tiny,
                    )
                    / max(float(np.mean(np.max(np.abs(ideal) ** 2, axis=0))), np.finfo(float).tiny)
                )
            )
        artifact = out / "beamforming.npz"
        np.savez_compressed(
            artifact,
            receiver_id=np.asarray(contract.receiver_id),
            transmitter_ids=np.asarray(obs.transmitters),
            weights=weights,
            effective_response=effective,
        )
        return metrics, [artifact]


class SignalRecoveryAdapter:
    """Evaluate recovered base-station IQ against the known RFGPT payload."""

    task_type = "signal_recovery"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        recovered = obs.arrays.get("recovered")
        payload = obs.arrays.get("payload")
        if recovered is None or payload is None:
            raise ValueError("signal recovery requires recovered and payload arrays")
        if recovered.ndim != 3 or payload.ndim != 2 or recovered.shape[1] != payload.shape[0]:
            raise ValueError("unexpected recovered/payload shape")
        source_metrics = []
        for source in range(recovered.shape[1]):
            length = min(recovered.shape[-1], payload.shape[-1])
            estimate = np.asarray(recovered[receiver, source, :length])
            truth = np.asarray(payload[source, :length])
            error = estimate - truth
            truth_power = float(np.mean(np.abs(truth) ** 2))
            nmse = float(np.mean(np.abs(error) ** 2) / max(truth_power, np.finfo(float).tiny))
            evm = float(np.sqrt(nmse))
            source_metrics.append(
                {
                    "transmitter_id": obs.transmitters[source],
                    "nmse": nmse,
                    "evm_rms": evm,
                    "samples": length,
                }
            )
        metrics = {
            "method": "known-payload-recovery-diagnostic",
            "receiver_id": contract.receiver_id,
            "source_count": len(source_metrics),
            "mean_nmse": float(np.mean([row["nmse"] for row in source_metrics])),
            "mean_evm_rms": float(np.mean([row["evm_rms"] for row in source_metrics])),
            "sources": source_metrics,
        }
        artifact = out / "signal_recovery.npz"
        np.savez_compressed(
            artifact,
            receiver_id=np.asarray(contract.receiver_id),
            transmitter_ids=np.asarray(obs.transmitters),
            recovered=recovered[receiver],
            payload=payload,
        )
        return metrics, [artifact]


def _qpsk_bits(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    return np.stack([values.real >= 0.0, values.imag >= 0.0], axis=-1).reshape(-1)


class BerEstimationAdapter:
    """Compute a deterministic hard-decision BER from recovered complex IQ."""

    task_type = "ber_estimation"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        recovered = obs.arrays.get("recovered")
        payload = obs.arrays.get("payload")
        if recovered is None or payload is None:
            raise ValueError("BER estimation requires recovered and payload arrays")
        rows = []
        for source in range(recovered.shape[1]):
            length = min(recovered.shape[-1], payload.shape[-1])
            estimate_bits = _qpsk_bits(recovered[receiver, source, :length])
            truth_bits = _qpsk_bits(payload[source, :length])
            errors = int(np.count_nonzero(estimate_bits != truth_bits))
            rows.append(
                {
                    "transmitter_id": obs.transmitters[source],
                    "bit_errors": errors,
                    "bits": int(truth_bits.size),
                    "ber": float(errors / max(truth_bits.size, 1)),
                }
            )
        metrics = {
            "method": "hard-decision-qpsk-sign-bits",
            "receiver_id": contract.receiver_id,
            "source_count": len(rows),
            "mean_ber": float(np.mean([row["ber"] for row in rows])),
            "sources": rows,
        }
        artifact = out / "ber_estimation.json"
        artifact.write_text(json.dumps(_plain(metrics), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        return metrics, [artifact]


class CirDiagnosticsAdapter:
    """Check path-resolved CIR arrays for finite, ordered, plausible paths."""

    task_type = "cir_diagnostics"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        taps = np.asarray(obs.arrays.get("taps"))
        delays = np.asarray(obs.arrays.get("tap_delay_s"))
        counts = np.asarray(obs.arrays.get("num_paths"))
        if taps.ndim != 3 or delays.ndim != 1 or counts.ndim != 2:
            raise ValueError("CIR diagnostics requires taps, tap_delay_s and num_paths")
        if receiver >= taps.shape[0]:
            raise ValueError("receiver index is outside CIR array")
        finite = bool(np.isfinite(taps).all() and np.isfinite(delays).all())
        ordered = bool(np.all(np.diff(delays) >= -np.finfo(float).eps))
        energy = np.sum(np.abs(taps[receiver]) ** 2, axis=-1)
        total_energy = float(np.sum(energy))
        dominant_fraction = float(np.max(energy) / max(total_energy, np.finfo(float).tiny))
        delay_mean = float(np.sum(delays * np.sum(np.abs(taps[receiver]) ** 2, axis=0)) / max(total_energy, np.finfo(float).tiny))
        delay_spread = float(
            np.sqrt(
                np.sum((delays - delay_mean) ** 2 * np.sum(np.abs(taps[receiver]) ** 2, axis=0))
                / max(total_energy, np.finfo(float).tiny)
            )
        )
        metrics = {
            "method": "path-resolved-cir-plausibility",
            "receiver_id": contract.receiver_id,
            "finite": finite,
            "delays_monotonic": ordered,
            "valid": bool(finite and ordered and np.all(counts[receiver] >= 0)),
            "transmitter_count": int(taps.shape[1]),
            "path_count": int(taps.shape[2]),
            "mean_num_paths": float(np.mean(counts[receiver])),
            "dominant_path_fraction": dominant_fraction,
            "delay_spread_s": delay_spread,
        }
        artifact = out / "cir_diagnostics.json"
        artifact.write_text(json.dumps(_plain(metrics), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        return metrics, [artifact]


class OfdmDiagnosticsAdapter:
    """Report waveform PAPR and spectral-flatness diagnostics per source.

    This adapter intentionally does not claim successful OFDM demodulation. It
    provides a deterministic signal-quality screen that can gate a later OFDM
    receiver task when a numerology and pilot map are supplied.
    """

    task_type = "ofdm_diagnostics"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        recovered = obs.arrays.get("recovered")
        if recovered is None or recovered.ndim != 3:
            raise ValueError("OFDM diagnostics requires recovered IQ")
        nfft = int(contract.parameters.get("nfft", min(64, recovered.shape[-1])))
        if nfft < 2 or nfft > recovered.shape[-1]:
            raise ValueError("nfft must be in [2, recovered sample count]")
        rows = []
        for source in range(recovered.shape[1]):
            signal = np.asarray(recovered[receiver, source])
            blocks = signal[: signal.size // nfft * nfft].reshape(-1, nfft)
            power = np.mean(np.abs(blocks) ** 2, axis=1)
            peak = np.max(np.abs(blocks) ** 2, axis=1)
            papr = 10.0 * np.log10(np.maximum(peak, np.finfo(float).tiny) / np.maximum(power, np.finfo(float).tiny))
            spectrum = np.abs(np.fft.fft(blocks, axis=-1)) ** 2 + np.finfo(float).tiny
            flatness = np.exp(np.mean(np.log(spectrum), axis=-1)) / np.mean(spectrum, axis=-1)
            rows.append(
                {
                    "transmitter_id": obs.transmitters[source],
                    "blocks": int(blocks.shape[0]),
                    "papr_db_mean": float(np.mean(papr)),
                    "papr_db_p95": float(np.percentile(papr, 95)),
                    "spectral_flatness_mean": float(np.mean(flatness)),
                }
            )
        metrics = {
            "method": "iq-fft-diagnostic",
            "receiver_id": contract.receiver_id,
            "nfft": nfft,
            "source_count": len(rows),
            "sources": rows,
        }
        artifact = out / "ofdm_diagnostics.json"
        artifact.write_text(json.dumps(_plain(metrics), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        return metrics, [artifact]


class MimoCsiAdapter:
    """Summarize the frequency-domain channel matrix and its conditioning."""

    task_type = "mimo_csi"

    @staticmethod
    def run(obs: PhysicalObservation, contract: PhysicalTaskContract, out: Path) -> dict[str, Any]:
        receiver = _require_receiver(obs, contract)
        cfr = np.asarray(obs.arrays.get("fir_cfr", obs.arrays.get("ideal_cfr")))
        if cfr.ndim != 3:
            raise ValueError("MIMO CSI requires a receiver-by-transmitter CFR")
        channel = cfr[receiver]
        singular_values = []
        ranks = []
        for subcarrier in range(channel.shape[-1]):
            values = np.linalg.svd(channel[:, subcarrier][None, :], compute_uv=False)
            singular_values.append(values)
            ranks.append(int(np.count_nonzero(values > np.max(values) * 1e-6)))
        singular = np.asarray(singular_values, dtype=float)
        max_sv = float(np.max(singular))
        min_sv = float(np.min(singular))
        metrics = {
            "method": "frequency-domain-csi-singular-value-summary",
            "receiver_id": contract.receiver_id,
            "transmitter_count": int(channel.shape[0]),
            "subcarrier_count": int(channel.shape[-1]),
            "effective_rank_mean": float(np.mean(ranks)),
            "singular_value_max": max_sv,
            "singular_value_min": min_sv,
            "condition_number": float(max_sv / max(min_sv, np.finfo(float).tiny)),
            "rank_interpretation": "single-receiver channel matrix rank is inherently limited",
        }
        artifact = out / "mimo_csi.npz"
        np.savez_compressed(artifact, receiver_id=np.asarray(contract.receiver_id), cfr=channel, singular_values=singular)
        return metrics, [artifact]


_ADAPTERS = {
    "channel_estimation": ChannelEstimationAdapter,
    "localization": LocalizationAdapter,
    "beamforming": BeamformingAdapter,
    "signal_recovery": SignalRecoveryAdapter,
    "ber_estimation": BerEstimationAdapter,
    "cir_diagnostics": CirDiagnosticsAdapter,
    "ofdm_diagnostics": OfdmDiagnosticsAdapter,
    "mimo_csi": MimoCsiAdapter,
    "localization_toa": ToaLocalizationAdapter,
    "localization_tdoa": TdoaLocalizationAdapter,
}


class PhysicalTaskScheduler:
    """Multi-agent scheduler backed by the existing auditable gateway allocator."""

    def __init__(
        self,
        manifest_path: str | Path,
        out: str | Path,
        *,
        device: Literal["cpu", "gpu"] = "cpu",
        expected_sha256: str | None = None,
    ):
        self.observation = PhysicalObservation.from_manifest(
            manifest_path, expected_sha256=expected_sha256
        )
        self.out = Path(out).expanduser().resolve()
        self.device = device
        self.state, self.provenance = gateway_state_from_manifest(
            self.observation.manifest_path,
            gateway_id="physical-task-gateway",
            run_id=self.observation.manifest.get("experiment", "signal-channel"),
            capabilities=_CAPABILITIES,
            estimated_latency_ms=1.0,
            require_live_sionna=True,
            require_independent_mat=True,
            expected_sha256=self.observation.manifest_sha256,
            require_waveform_hashes=True,
        )

    def _request(self, contract: PhysicalTaskContract) -> TaskRequest:
        if Path(contract.input_manifest).expanduser().resolve() != self.observation.manifest_path:
            raise ValueError(f"task {contract.task_id} references a different manifest")
        if contract.input_sha256 != self.observation.manifest_sha256:
            raise ValueError(f"task {contract.task_id} input hash mismatch")
        return TaskRequest(
            task_id=contract.task_id,
            task_type=contract.task_type,
            receiver_id=contract.receiver_id,
            required_capabilities=frozenset({contract.task_type}),
            min_sinr_db=contract.min_quality_db,
            max_latency_ms=contract.max_latency_ms,
            priority=contract.priority,
            exclusive=contract.exclusive,
            estimated_cost=contract.estimated_cost,
            allow_evm_proxy=contract.allow_evm_proxy,
        )

    def run(self, contracts: list[PhysicalTaskContract]) -> dict[str, Any]:
        if self.out.exists():
            raise FileExistsError(self.out)
        if not contracts or len(contracts) > 32:
            raise ValueError("physical persistent run requires 1 to 32 contracts")
        contracts = [PhysicalTaskContract.model_validate(c.model_dump()) for c in contracts]
        requests = [self._request(c) for c in contracts]
        decision = allocate_tasks(self.state, requests)
        reserved = apply_allocation(
            self.state, requests, decision, expected_sha256=decision["rollback_point"]
        )
        self.out.mkdir(parents=True)
        plan = {
            "schema_id": "persistent-physical-plan-v1",
            "controller": "physical-task-scheduler-v1",
            "device": self.device,
            "input_manifest": str(self.observation.manifest_path),
            "input_sha256": self.observation.manifest_sha256,
            "state_sha256": self.state.state_sha256,
            "contracts": [c.model_dump() for c in contracts],
            "provenance": self.provenance,
        }
        emit_json(self.out / "plan.json", plan)
        assignment_by_id = {row["task_id"]: row for row in decision["assignments"]}
        results: list[dict[str, Any]] = []
        for contract in contracts:
            assignment = assignment_by_id.get(contract.task_id)
            if assignment is None:
                result = PhysicalTaskResult(
                    task_id=contract.task_id,
                    task_type=contract.task_type,
                    agent_role=contract.agent_role,
                    status="rejected",
                    input_sha256=self.observation.manifest_sha256,
                    result_sha256=hashlib.sha256(contract.task_id.encode()).hexdigest(),
                    output_path=str(self.out / contract.task_id),
                    error="gateway allocation rejected task",
                )
                results.append(result.model_dump())
                continue
            task_out = self.out / contract.task_id
            task_out.mkdir()
            try:
                metrics, artifacts = _ADAPTERS[contract.task_type].run(
                    self.observation, contract, task_out
                )
                artifact_paths = [str(item.relative_to(self.out)) for item in artifacts]
                payload = {
                    "task_id": contract.task_id,
                    "task_type": contract.task_type,
                    "agent_role": contract.agent_role,
                    "input_sha256": self.observation.manifest_sha256,
                    "metrics": _plain(metrics),
                    "artifact_paths": artifact_paths,
                    "assignment": assignment,
                    "physical_validation": "unvalidated",
                }
                result_hash = hashlib.sha256(canonical(payload)).hexdigest()
                result = PhysicalTaskResult(
                    **payload,
                    status="succeeded",
                    result_sha256=result_hash,
                    output_path=str(task_out),
                )
            except Exception as exc:
                result = PhysicalTaskResult(
                    task_id=contract.task_id,
                    task_type=contract.task_type,
                    agent_role=contract.agent_role,
                    status="failed",
                    input_sha256=self.observation.manifest_sha256,
                    result_sha256=hashlib.sha256(
                        f"{contract.task_id}:{type(exc).__name__}:{exc}".encode()
                    ).hexdigest(),
                    output_path=str(task_out),
                    error=f"{type(exc).__name__}: {exc}",
                )
            emit_json(task_out / "result.json", result.model_dump())
            results.append(result.model_dump())
        rolled_back = rollback_allocation(
            reserved,
            self.state,
            requests,
            decision,
            expected_sha256=decision["rollback_point"],
        )
        schedule = {
            "schema_id": "persistent-physical-schedule-v1",
            "run_id": "physical-" + hashlib.sha256(canonical(plan)).hexdigest()[:16],
            "input_manifest": str(self.observation.manifest_path),
            "input_sha256": self.observation.manifest_sha256,
            "device": self.device,
            "gateway_state_sha256": self.state.state_sha256,
            "next_state_sha256": reserved.state_sha256,
            "allocation": decision,
            "results": results,
            "rollback_verified": rolled_back.state_sha256 == self.state.state_sha256,
            "physical_validation": "unvalidated",
        }
        emit_json(self.out / "schedule.json", schedule)
        emit_json(
            self.out / "persistent_task.json",
            {
                "schema_id": "persistent-physical-task-v1",
                "status": "succeeded"
                if all(row["status"] in ("succeeded", "rejected") for row in results)
                and any(row["status"] == "succeeded" for row in results)
                else "failed",
                "run_id": schedule["run_id"],
                "schedule_sha256": hash_file(self.out / "schedule.json"),
                "input_sha256": self.observation.manifest_sha256,
                "succeeded": sum(row["status"] == "succeeded" for row in results),
                "rejected": sum(row["status"] == "rejected" for row in results),
                "failed": sum(row["status"] == "failed" for row in results),
                "rollback_verified": schedule["rollback_verified"],
                "physical_validation": "unvalidated",
            },
        )
        return schedule


def default_contracts(
    manifest_path: str | Path,
    *,
    expected_sha256: str | None = None,
    task_types: tuple[str, ...] = _DEFAULT_TASK_TYPES,
):
    """Create one contract per selected task type and receiver."""
    obs = PhysicalObservation.from_manifest(manifest_path, expected_sha256=expected_sha256)
    return [
        PhysicalTaskContract(
            task_id=f"{task_type}-{receiver}",
            task_type=task_type,
            agent_role=_ROLE_FOR_TASK[task_type],
            input_manifest=str(obs.manifest_path),
            input_sha256=obs.manifest_sha256,
            receiver_id=receiver,
            priority=3 if task_type == "channel_estimation" else 2,
            estimated_cost=0.1,
            exclusive=False,
            device="cpu",
            parameters={"method": "auto"} if task_type == "localization" else {},
        )
        for receiver in obs.receivers
        for task_type in task_types
    ]


def run_persistent_physical_experiment(
    manifest_path: str | Path,
    out: str | Path,
    *,
    device: Literal["cpu", "gpu"] = "cpu",
    task_types: tuple[str, ...] = _DEFAULT_TASK_TYPES,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Run the baseline multi-agent physical-task experiment."""
    contracts = default_contracts(
        manifest_path,
        expected_sha256=expected_sha256,
        task_types=task_types,
    )
    contracts = [contract.model_copy(update={"device": device}) for contract in contracts]
    return PhysicalTaskScheduler(
        manifest_path, out, device=device, expected_sha256=expected_sha256
    ).run(contracts)


def verify_persistent_physical_run(path: str | Path) -> dict[str, Any]:
    """Verify schedule and result hashes without executing a physical solver."""
    folder = Path(path).expanduser().resolve()
    schedule_path = folder / "schedule.json"
    task_path = folder / "persistent_task.json"
    if not schedule_path.is_file() or not task_path.is_file():
        raise FileNotFoundError("physical persistent run is missing schedule.json or persistent_task.json")
    schedule = json.loads(schedule_path.read_text())
    task = json.loads(task_path.read_text())
    if task.get("schedule_sha256") != _sha256(schedule_path):
        raise ValueError("persistent physical schedule hash mismatch")
    for row in schedule.get("results", []):
        result_path = folder / Path(row["output_path"]).name / "result.json"
        if row.get("status") in ("succeeded", "failed") and not result_path.is_file():
            raise ValueError(f"missing result for {row.get('task_id')}")
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            if result.get("task_id") != row.get("task_id"):
                raise ValueError("physical task result identity mismatch")
    return {
        "schema_id": "persistent-physical-verification-v1",
        "run_id": schedule.get("run_id"),
        "schedule_sha256": _sha256(schedule_path),
        "task_status": task.get("status"),
        "result_count": len(schedule.get("results", [])),
        "succeeded": sum(row.get("status") == "succeeded" for row in schedule.get("results", [])),
        "rejected": sum(row.get("status") == "rejected" for row in schedule.get("results", [])),
        "failed": sum(row.get("status") == "failed" for row in schedule.get("results", [])),
        "rollback_verified": bool(schedule.get("rollback_verified")),
        "physical_validation": "unvalidated",
    }


def register_cli(sub) -> None:
    """Register the persistent physical-task command with the main CLI."""
    cli = sub.add_parser(
        "physical-task",
        help="Run auditable multi-agent channel-estimation, localization and beamforming tasks",
    )
    modes = cli.add_subparsers(dest="physical_task_op", required=True)
    run = modes.add_parser("run", help="Run the baseline persistent physical-task experiment")
    run.add_argument("manifest", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    run.add_argument(
        "--task-type",
        action="append",
        choices=_TASK_TYPES,
        dest="task_types",
        help="Restrict the baseline to one or more task types",
    )
    run.add_argument("--expect-sha256")
    plan = modes.add_parser("plan", help="Print baseline physical-task contracts")
    plan.add_argument("manifest", type=Path)
    plan.add_argument("--expect-sha256")
    verify = modes.add_parser("verify", help="Verify a persistent physical-task run")
    verify.add_argument("path", type=Path)


def run_cli(args) -> dict[str, Any]:
    if args.physical_task_op == "verify":
        return verify_persistent_physical_run(args.path)
    if args.physical_task_op == "plan":
        contracts = default_contracts(args.manifest, expected_sha256=args.expect_sha256)
        return {
            "schema_id": "persistent-physical-plan-preview-v1",
            "input_manifest": str(Path(args.manifest).expanduser().resolve()),
            "input_sha256": contracts[0].input_sha256 if contracts else None,
            "contracts": [contract.model_dump() for contract in contracts],
        }
    return run_persistent_physical_experiment(
        args.manifest,
        args.out,
        device=args.device,
        task_types=tuple(args.task_types or _DEFAULT_TASK_TYPES),
        expected_sha256=args.expect_sha256,
    )
