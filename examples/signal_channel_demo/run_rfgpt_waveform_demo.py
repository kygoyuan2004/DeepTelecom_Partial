#!/usr/bin/env python3
"""Run a multi-point channel smoke test from an existing RFGPT MAT waveform.

The input file is a pre-generated RFGPT artifact. This script does not invoke
MATLAB. It keeps the MAT waveform intact, applies deterministic path-resolved
channels, converts one CIR to CFR, and recovers both source payloads from each
receiver with the pilot/code separator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signal_channel import (  # noqa: E402
    ChannelPath,
    LinkChannel,
    MultiBaseStationScene,
    build_training_frames,
    load_rfgpt_waveform,
    orthogonal_pilots,
    separate_and_recover,
)
from signal_channel.sionna_adapter import cir_to_cfr  # noqa: E402


DEFAULT_MAT = ROOT / "scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000001.mat"


def _build_scene(sample_rate_hz: float) -> MultiBaseStationScene:
    scene = MultiBaseStationScene()
    links = {
        "point-001": {
            "bs-001": [(0.72 + 0.16j, 2), (0.13 - 0.04j, 5)],
            "bs-002": [(-0.31 + 0.42j, 1), (0.08 + 0.05j, 4)],
        },
        "point-002": {
            "bs-001": [(0.43 - 0.25j, 3), (0.09 + 0.11j, 6)],
            "bs-002": [(0.26 + 0.30j, 2), (-0.07 + 0.08j, 7)],
        },
    }
    for receiver_id, transmitters in links.items():
        for tx_id, paths in transmitters.items():
            channel_paths = [
                ChannelPath(gain=gain, delay_samples=delay, path_id=f"{tx_id}-p{idx}")
                for idx, (gain, delay) in enumerate(paths)
            ]
            scene.add_link(
                receiver_id,
                tx_id,
                LinkChannel(
                    paths=channel_paths,
                    sample_rate_hz=sample_rate_hz,
                    tx_id=tx_id,
                    rx_id=receiver_id,
                ),
            )
    return scene


def run(mat_path: Path, output_dir: Path, num_samples: int, noise_std: float) -> dict:
    waveform = load_rfgpt_waveform(mat_path, tx_id="bs-001", technology="LTE-UL")
    x = waveform.as_1d()[: int(num_samples)]
    if x.size < int(num_samples):
        raise ValueError(f"{mat_path} has only {x.size} samples")
    payloads = {
        "bs-001": x,
        "bs-002": (x * np.exp(1j * 0.73)).astype(np.complex64),
    }
    pilots = orthogonal_pilots(2, 32, seed=17)
    frames, layout = build_training_frames(payloads, pilots, guard_samples=8)
    scene = _build_scene(waveform.sample_rate_hz)
    received, _ = scene.propagate(
        frames,
        noise_std=float(noise_std),
        seed=22,
        return_contributions=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_mat": str(mat_path),
        "source_is_preexisting_rfgpt_artifact": True,
        "matlab_generated_this_run": False,
        "source_shape": list(waveform.samples.shape),
        "sample_rate_hz": waveform.sample_rate_hz,
        "duration_s": waveform.duration_s,
        "payload_samples": int(num_samples),
        "receivers": {},
    }
    for receiver_id, received_iq in received.items():
        result = separate_and_recover(
            received_iq,
            frames,
            pilots,
            layout=layout,
            max_delay_samples=8,
            ridge=1e-6,
        )
        receiver_summary = {
            "received_samples": int(received_iq.size),
            "pilot_fit_relative_residual": float(result["pilot_fit_relative_residual"]),
            "mean_block_fit_relative_residual": float(result["mean_block_fit_relative_residual"]),
            "metrics": {},
        }
        np.savez_compressed(
            output_dir / f"{receiver_id}_received.npz",
            samples=received_iq,
            sample_rate_hz=waveform.sample_rate_hz,
        )
        for tx_id, reference in payloads.items():
            recovered = result["recovered_payloads"][tx_id]
            error = recovered[: reference.size] - reference
            reference_power = max(float(np.vdot(reference, reference).real), 1e-12)
            nmse = float(np.vdot(error, error).real / reference_power)
            receiver_summary["metrics"][tx_id] = {
                "nmse": nmse,
                "evm": float(np.sqrt(nmse)),
                "estimated_taps_abs": np.abs(result["estimated_taps"][tx_id]).round(6).tolist(),
            }
            np.savez_compressed(
                output_dir / f"{receiver_id}_{tx_id}_recovered.npz",
                samples=recovered,
                sample_rate_hz=waveform.sample_rate_hz,
            )
        summary["receivers"][receiver_id] = receiver_summary

    path_gains = np.asarray([0.72 + 0.16j, 0.13 - 0.04j])
    path_delays_s = np.asarray([2, 5], dtype=float) / waveform.sample_rate_hz
    frequencies_hz = np.fft.fftfreq(256, d=1.0 / waveform.sample_rate_hz)
    cfr = cir_to_cfr(path_gains, path_delays_s, frequencies_hz)
    summary["cfr"] = {
        "shape": list(cfr.shape),
        "frequencies_hz": int(frequencies_hz.size),
        "dc_abs": float(abs(cfr[0])),
        "path_delays_s": path_delays_s.tolist(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=Path, default=DEFAULT_MAT)
    parser.add_argument("--output", type=Path, default=Path("/tmp/rfgpt_lte_multisite_demo"))
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--noise-std", type=float, default=2e-4)
    args = parser.parse_args()
    print(json.dumps(run(args.mat, args.output, args.num_samples, args.noise_std), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
