"""Generate and replay the documented joint receiver examples in a fresh directory."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import AntennaArray, Transmitter
from .joint import generate_joint, joint_preset
from .receiver import ReceiverConfig, evaluate_receiver, verify_receiver


def example_config(name):
    config = joint_preset("joint")
    config.symbols_per_frame = 64
    if name == "siso":
        config.link.radio.subcarriers = 32
        config.noise_dbm = -65.0
    elif name in ("mimo", "stress"):
        config.link.antenna = AntennaArray(columns=2, horizontal_spacing_lambda=4.0)
        config.link.rx_antenna = AntennaArray(columns=4, horizontal_spacing_lambda=3.5)
        y = -7.0 if name == "mimo" else -10.0
        config.link.transmitters.append(
            Transmitter(name="Other", position_m=[3.0, y, 7.0], power_dbm=27.0)
        )
        config.link.receivers[0].position_m = [18.0, 0.0, 8.0]
        config.pilots = 4
        config.noise_dbm = -67.0
        config.motion.carriers_hz = [3.5e9, 28e9]
    else:
        raise ValueError("unknown receiver example")
    return config


def generate_examples(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    requests = {
        "siso": [("siso", "BS", "siso", "perfect")],
        "mimo": [
            (f"{csi}-{method}", "BS", method, csi)
            for csi in ("perfect", "ls")
            for method in ("zf", "mmse")
        ]
        + [("other-ls-mmse", "Other", "mmse", "ls")],
        "stress": [("perfect-zf", "BS", "zf", "perfect")],
    }
    metrics = {}
    with TemporaryDirectory(dir=out.parent, prefix=".receiver-examples-") as tmp:
        root = Path(tmp) / "suite"
        for name, specs in requests.items():
            source = root / name / "joint"
            generate_joint(example_config(name), source)
            metrics[name] = {}
            for folder, tx, method, csi in specs:
                request = ReceiverConfig(tx=tx, rx="UE", method=method, csi=csi)
                result = root / name / folder
                produced = evaluate_receiver(source, request, result)
                replay = verify_receiver(source, result)
                if produced != replay:
                    raise ValueError("receiver replay changed")
                metrics[name][folder] = replay["summary"]["ber"]
        root.rename(out)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(generate_examples(parser.parse_args().out), indent=2, allow_nan=False))
