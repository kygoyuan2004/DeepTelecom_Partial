"""Reconstruct a two-aircraft echo from separate, phase-aligned observations."""

import argparse
import json
from pathlib import Path

import numpy as np

import deeptelecom as dt
from deeptelecom.uav import simulate, verify_echo


def compare():
    config = dt.load_config("configs/uav_fleet.yaml")
    data, metadata = simulate(config)
    verify_echo(config, data)
    targets = [config.uav, *config.companions]
    single = config.model_copy(deep=True)
    single.companions = []
    parts = []
    for target in targets:
        single.uav = target
        series, _ = simulate(single)
        parts.append(series)
    errors = {}
    for key in ("echo_ports_raw", "echo_ports", "echo", "stft"):
        expected = sum(d[key] for d in parts)
        errors[key] = float(np.max(abs(data[key] - expected)))
        np.testing.assert_allclose(data[key], expected, rtol=1e-9, atol=1e-23)
    # Cross terms in the complex sum distinguish a coherent echo from a power sum.
    power_sum = sum(abs(d["echo"]) ** 2 for d in parts)
    return {
        "config": "configs/uav_fleet.yaml",
        "targets": metadata["targets"],
        "stations": metadata["stations"],
        "site_power_dbm": data["site_power_dbm"].tolist(),
        "duration_s": metadata["duration_s"],
        "shapes": {
            k: list(data[k].shape) for k in ("fleet_echo_ports", "echo_ports", "echo", "stft")
        },
        "max_absolute_difference_from_sum_of_separate_runs": errors,
        "mean_normalized_power_coherent": np.mean(abs(data["echo"]) ** 2, axis=1).tolist(),
        "mean_normalized_power_incoherent": np.mean(power_sum, axis=1).tolist(),
        "scope": "Internal consistency only. Scalar weights without calibrated radar cross sections.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional new JSON file for the summary")
    args = parser.parse_args()
    report = json.dumps(compare(), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(report + "\n")
    print(report)
