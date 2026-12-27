"""Run an offline functional check against the installed DeepTelecom CLI."""

import argparse
import shutil
import sys
from pathlib import Path

if __package__:
    from .e2e_managed import Session, read, require, save
else:
    from e2e_managed import Session, read, require, save


def check(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    run = Session(root, Path(sys.executable))
    configs = Path(__file__).resolve().parents[1] / "configs"
    checks = {}
    stage = "RIS"
    try:
        shutil.copyfile(configs / "ris_blocked.yaml", root / "panel.yaml")
        run("optimize", "ris", "optimize", "panel.yaml", "--out", "panel")
        panel = run("verify_panel", "ris", "verify-program", "panel")
        require(panel["integrity"] == "PASS" and panel["cells"] == 256, "RIS control mismatch")
        checks[stage] = {"status": "PASS", "cells": panel["cells"]}
        print("PASS  RIS  256 cells", flush=True)

        stage = "joint"
        shutil.copyfile(configs / "joint.yaml", root / "joint.yaml")
        run("generate", "generate", "joint.yaml", "--out", "joint")
        run("verify", "verify", "joint")
        result = read(root / "joint/joint.json")
        require(result["status"] == "complete", "joint run incomplete")
        require(result["cfr_shape"] == [1, 8, 1, 1, 1, 1, 9], "unexpected channel shape")
        require(result["echo_shape"] == [1, 1, 2048], "unexpected echo shape")
        checks[stage] = {"status": "PASS", "frames": 8, "echo_samples": 2048}
        print("PASS  Joint channel and UAV echo  8 frames, 2048 samples", flush=True)

        stage = "managed"
        request = "运行联合仿真，雨强25mm/h，RIS聚焦"
        run("plan", "managed", "plan", request, "--out", "plan.json")
        job = run("execute", "managed", "run", request, "--proposal", "plan.json", "--out", "job")
        ref = ["job", "--pin", job["pin"]]
        receipt = run("receipt", "managed", "verify", *ref)
        require(receipt["integrity"] == "PASS", "receipt verification failed")
        run("explain", "managed", "explain", *ref)
        yes = run("power", "managed", "use", "job", "功率", "--pin", job["pin"])
        no = run("deployment", "managed", "use", "job", "实网部署", "--pin", job["pin"])
        require(yes["allowed"] and not no["allowed"], "unexpected result-use decision")
        checks[stage] = {"status": "PASS", "receipt_sha256": job["pin"]}
        print("PASS  Managed execution and permitted uses", flush=True)

        stage = "replay"
        replay = run("replay", "managed", "replay", *ref, "--out", "replay")
        require(
            replay["origin_pin"] == job["pin"] and replay["within_tolerance"], "replay mismatch"
        )
        checks[stage] = {"status": "PASS", "tensors": replay["tensors"]}
        print(f"PASS  Replay  {replay['tensors']} tensors")
    except Exception as exc:
        checks[stage] = {"status": "FAIL", "reason": str(exc)}
        raise
    finally:
        save(root / "checks.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    try:
        check(parser.parse_args().out.absolute())
    except FileExistsError as exc:
        parser.error(f"Use a new output directory. {exc}")
