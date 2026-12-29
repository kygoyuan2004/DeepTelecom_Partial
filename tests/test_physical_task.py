from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from deeptelecom.physical_task import (
    PhysicalTaskContract,
    run_persistent_physical_experiment,
    verify_persistent_physical_run,
)


def _fixture_manifest(folder):
    rng = np.random.default_rng(3)
    taps = np.array(
        [
            [[1 + 0.1j, 0.2 + 0.0j], [0.4 + 0.2j, 0.1 - 0.1j]],
            [[0.8 + 0.0j, 0.1 + 0.1j], [0.5 + 0.1j, 0.2 + 0.0j]],
        ],
        dtype=np.complex128,
    )
    estimated = taps + 1e-3 * (rng.normal(size=taps.shape) + 1j * rng.normal(size=taps.shape))
    cfr = np.fft.fftshift(np.fft.fft(taps, n=8, axis=-1), axes=-1)
    contribution = rng.normal(size=(2, 2, 16)) + 1j * rng.normal(size=(2, 2, 16))
    payload = np.array(
        [[1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j], [1 - 1j, 1 + 1j, -1 + 1j, -1 - 1j]],
        dtype=np.complex64,
    )
    recovered = np.stack([payload, payload], axis=0).astype(np.complex64)
    recovered[0, 0, 0] *= -1
    data_path = folder / "data.npz"
    np.savez_compressed(
        data_path,
        taps=taps,
        tap_delay_s=np.array([0.0, 1e-8]),
        num_paths=np.array([[2, 2], [2, 2]], dtype=np.int64),
        estimated_taps_sqrt_mw=estimated,
        fir_cfr=cfr,
        ideal_cfr=cfr,
        contribution_sqrt_mw=contribution,
        tx_m=np.array([[0.0, 0.0, 10.0], [20.0, 0.0, 10.0]]),
        rx_m=np.array([[8.0, 2.0, 1.5], [14.0, -2.0, 1.5]]),
        frequency_offset_hz=np.linspace(-1.0, 1.0, 8),
        payload=payload,
        recovered=recovered,
    )
    data_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "deeptelecom-signal-channel-v0",
        "data_sha256": data_sha256,
        "experiment": "physical-task-test",
        "propagation": {
            "backend": "sionna.rt.PathSolver",
            "live_sionna_rt": True,
        },
        "waveforms": {
            "independent_mat_files": True,
            "bs-001": {"sha256": "1" * 64, "sha256_samples": "2" * 64},
            "bs-002": {"sha256": "3" * 64, "sha256_samples": "4" * 64},
        },
        "scene": {
            "transmitters": ["bs-001", "bs-002"],
            "receivers": ["point-001", "point-002"],
        },
        "metrics": {
            "point-001": {
                "sources": {
                    "bs-001": {"evm_rms": 1e-3},
                    "bs-002": {"evm_rms": 2e-3},
                }
            },
            "point-002": {
                "sources": {
                    "bs-001": {"evm_rms": 2e-3},
                    "bs-002": {"evm_rms": 1e-3},
                }
            },
        },
    }
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf8")
    return path


def test_physical_contract_rejects_wrong_agent_role(tmp_path):
    with pytest.raises(ValueError):
        PhysicalTaskContract(
            task_id="bad",
            task_type="localization",
            agent_role="channel_agent",
            input_manifest=str(tmp_path / "manifest.json"),
            input_sha256="0" * 64,
            receiver_id="point-001",
        )


def test_persistent_physical_scheduler_runs_three_task_types(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    out = tmp_path / "run"
    schedule = run_persistent_physical_experiment(manifest, out)
    assert schedule["rollback_verified"] is True
    assert len(schedule["results"]) == 6
    assert all(row["status"] == "succeeded" for row in schedule["results"])
    verification = verify_persistent_physical_run(out)
    assert verification["succeeded"] == 6
    assert verification["failed"] == 0
    assert verification["rollback_verified"] is True
    assert (out / "channel_estimation-point-001" / "channel_estimation.npz").is_file()
    assert (out / "localization-point-002" / "localization.npz").is_file()
    assert (out / "beamforming-point-001" / "beamforming.npz").is_file()


def test_hybrid_geometry_localization_exposes_range_residuals(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    out = tmp_path / "geometry"
    from deeptelecom.physical_task import PhysicalObservation, PhysicalTaskScheduler

    observation = PhysicalObservation.from_manifest(manifest)
    contract = PhysicalTaskContract(
        task_id="geometry-point-001",
        task_type="localization",
        agent_role="localization_agent",
        input_manifest=str(observation.manifest_path),
        input_sha256=observation.manifest_sha256,
        receiver_id="point-001",
        exclusive=False,
        parameters={"method": "hybrid_geometry", "height_prior_m": 1.5},
    )
    schedule = PhysicalTaskScheduler(
        manifest, out, expected_sha256=observation.manifest_sha256
    ).run([contract])
    metrics = schedule["results"][0]["metrics"]
    assert metrics["method"] == "hybrid_range_geometry"
    assert metrics["range_residual_rms_m"] >= 0
    assert metrics["geometry_condition_number"] > 1


def test_extended_signal_and_cir_tasks_run(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    out = tmp_path / "extended"
    schedule = run_persistent_physical_experiment(
        manifest,
        out,
        task_types=("signal_recovery", "ber_estimation", "cir_diagnostics"),
    )
    assert len(schedule["results"]) == 6
    assert all(row["status"] == "succeeded" for row in schedule["results"])
    assert (out / "signal_recovery-point-001" / "signal_recovery.npz").is_file()
    assert (out / "ber_estimation-point-001" / "ber_estimation.json").is_file()
    assert (out / "cir_diagnostics-point-002" / "cir_diagnostics.json").is_file()
    metrics = schedule["results"][0]["metrics"]
    assert metrics["mean_evm_rms"] >= 0


def test_ofdm_and_mimo_tasks_run(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    out = tmp_path / "extra"
    schedule = run_persistent_physical_experiment(
        manifest,
        out,
        task_types=("ofdm_diagnostics", "mimo_csi"),
    )
    assert len(schedule["results"]) == 4
    assert all(row["status"] == "succeeded" for row in schedule["results"])
    by_type = {row["task_type"]: row for row in schedule["results"]}
    assert by_type["ofdm_diagnostics"]["metrics"]["source_count"] == 2
    assert by_type["mimo_csi"]["metrics"]["transmitter_count"] == 2


def test_toa_tdoa_multibase_localization_reduces_error(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    from deeptelecom.physical_task import PhysicalObservation, PhysicalTaskScheduler

    observation = PhysicalObservation.from_manifest(manifest)
    anchors = np.array(
        [[0.0, 0.0, 10.0], [20.0, 0.0, 10.0], [0.0, 20.0, 10.0], [20.0, 20.0, 10.0]],
        dtype=float,
    )
    c = 299_792_458.0
    clock_bias = 35e-9
    contracts = []
    for receiver_index, receiver_id in enumerate(observation.receivers):
        target = observation.arrays["rx_m"][receiver_index]
        toa = np.linalg.norm(anchors - target, axis=1) / c + clock_bias
        tdoa = toa - toa[0]
        common = {
            "anchor_positions_m": anchors.tolist(),
            "observation_source": "unit_test_multibase_timing",
            "dimension": 2,
            "height_prior_m": float(target[2]),
        }
        contracts.extend(
            [
                PhysicalTaskContract(
                    task_id=f"toa-{receiver_id}",
                    task_type="localization_toa",
                    agent_role="localization_agent",
                    input_manifest=str(observation.manifest_path),
                    input_sha256=observation.manifest_sha256,
                    receiver_id=receiver_id,
                    parameters={**common, "toa_s": toa.tolist()},
                ),
                PhysicalTaskContract(
                    task_id=f"tdoa-{receiver_id}",
                    task_type="localization_tdoa",
                    agent_role="localization_agent",
                    input_manifest=str(observation.manifest_path),
                    input_sha256=observation.manifest_sha256,
                    receiver_id=receiver_id,
                    parameters={**common, "tdoa_s": tdoa.tolist()},
                ),
            ]
        )
    out = tmp_path / "timing"
    schedule = PhysicalTaskScheduler(
        manifest, out, expected_sha256=observation.manifest_sha256
    ).run(contracts)
    assert all(row["status"] == "succeeded" for row in schedule["results"])
    for row in schedule["results"]:
        assert row["metrics"]["anchor_count"] == 4
        assert row["metrics"]["position_error_m"] < 1e-5


def test_localization_auto_selects_toa_when_live_timing_is_available(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    from deeptelecom.physical_task import PhysicalObservation, PhysicalTaskScheduler

    observation = PhysicalObservation.from_manifest(manifest)
    anchors = np.array(
        [[0.0, 0.0, 10.0], [20.0, 0.0, 10.0], [0.0, 20.0, 10.0], [20.0, 20.0, 10.0]],
        dtype=float,
    )
    target = observation.arrays["rx_m"][0]
    toa = np.linalg.norm(anchors - target, axis=1) / 299_792_458.0 + 25e-9
    observation.arrays["tx_m"] = anchors
    observation.manifest["scene"]["transmitters"] = [
        "bs-001",
        "bs-002",
        "bs-003",
        "bs-004",
    ]
    observation.arrays["toa_s"] = toa.reshape(1, -1)
    observation.arrays["toa_valid"] = np.ones((1, len(anchors)), dtype=bool)
    contract = PhysicalTaskContract(
        task_id="auto-point-001",
        task_type="localization",
        agent_role="localization_agent",
        input_manifest=str(observation.manifest_path),
        input_sha256=observation.manifest_sha256,
        receiver_id="point-001",
        parameters={"method": "auto", "height_prior_m": float(target[2])},
    )
    from deeptelecom.physical_task import LocalizationAdapter

    output = tmp_path / "auto"
    output.mkdir()
    metrics, _ = LocalizationAdapter.run(observation, contract, output)
    assert metrics["method"] == "toa_nonlinear_least_squares"
    assert metrics["position_error_m"] < 1e-5


def test_timing_localization_accepts_robust_loss(tmp_path):
    manifest = _fixture_manifest(tmp_path)
    from deeptelecom.physical_task import PhysicalObservation, PhysicalTaskContract, ToaLocalizationAdapter

    observation = PhysicalObservation.from_manifest(manifest)
    anchors = np.array(
        [[0.0, 0.0, 10.0], [20.0, 0.0, 10.0], [0.0, 20.0, 10.0], [20.0, 20.0, 10.0]],
        dtype=float,
    )
    observation.manifest["scene"]["transmitters"] = [
        "bs-001",
        "bs-002",
        "bs-003",
        "bs-004",
    ]
    observation.arrays["tx_m"] = anchors
    target = observation.arrays["rx_m"][0]
    toa = np.linalg.norm(anchors - target, axis=1) / 299_792_458.0
    toa[-1] += 100e-9
    contract = PhysicalTaskContract(
        task_id="robust-point-001",
        task_type="localization_toa",
        agent_role="localization_agent",
        input_manifest=str(observation.manifest_path),
        input_sha256=observation.manifest_sha256,
        receiver_id="point-001",
        parameters={
            "anchor_positions_m": anchors.tolist(),
            "toa_s": toa.tolist(),
            "dimension": 2,
            "height_prior_m": float(target[2]),
            "robust_loss": "cauchy",
            "robust_f_scale_m": 0.2,
        },
    )
    output = tmp_path / "robust"
    output.mkdir()
    metrics, _ = ToaLocalizationAdapter.run(observation, contract, output)
    assert metrics["method"] == "toa_robust_cauchy"
    assert metrics["solver_loss"] == "cauchy"
