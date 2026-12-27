"""One local entry point. No remote job submission."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from . import Trajectory, __version__, api, capabilities, load_config
from .bundle import load
from .config import SimulationConfig
from .scenes import inspect_xml


def main(argv=None):
    parser = argparse.ArgumentParser(prog="deeptelecom")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="op", required=True)
    sub.add_parser("capabilities")
    compare = sub.add_parser("compare", help="Compare verified, independently executed runs")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--expect-sha256")
    compare.add_argument("--candidate-sha256")
    compare.add_argument("--require-reproducible", action="store_true")
    preset = sub.add_parser("preset", help="List built-in examples or export editable YAML")
    preset.add_argument("name", nargs="?")
    preset.add_argument("--out", type=Path)
    for op in ["inspect", "verify", "asset", "validate", "generate", "replay"]:
        p = sub.add_parser(op)
        p.add_argument("path", type=Path)
        if op in ("generate", "validate", "replay"):
            p.add_argument("--local-scene", type=Path)
        if op in ("generate", "validate"):
            p.add_argument("--device", choices=["cpu", "gpu"])
            p.add_argument("--trajectory-csv", type=Path)
        if op in ("generate", "replay"):
            p.add_argument("--out", type=Path, required=True)
        if op == "generate":
            p.add_argument("--parent", type=Path)
            p.add_argument(
                "--resume", action="store_true", help="Resume an interrupted joint or radar run"
            )
        if op == "verify":
            p.add_argument("--expect-sha256")
    from . import (
        calibration,
        corpus_cli,
        joint_cli,
        managed,
        official_cli,
        official_uav,
        physical_task,
        receiver_cli,
        ris_cli,
        ris_estimation,
        signal_cli,
    )
    from .joint import JOINT_PRESETS

    signal_cli.register(sub)
    official_cli.register(sub)
    official_uav.register(sub)
    joint_cli.register(sub)
    corpus_cli.register(sub)

    managed.register(sub)
    calibration.register(sub)

    receiver_cli.register(sub)
    ris_cli.register(sub)
    ris_estimation.register(sub)
    physical_task.register_cli(sub)
    sequence = sub.add_parser("sequence", help="Time-synchronized BS, UE and panel trajectories")
    sequence.add_argument("path", type=Path, metavar="CONFIG")
    sequence.add_argument("--plan", type=Path, required=True)
    sequence.add_argument("--out", type=Path, required=True)
    sequence.add_argument("--resume", action="store_true")
    sequence.add_argument("--profile", type=Path, help="Calibration for a single RIS carrier")
    sequence.add_argument("--device", choices=("cpu", "gpu"))
    sub.add_parser("verify-sequence").add_argument("path", type=Path)
    batch = sub.add_parser("batch")
    batch.add_argument("configs", type=Path, nargs="+")
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--resume", action="store_true")
    agent = sub.add_parser("agent")
    agent.add_argument("request")
    agent.add_argument("--out", type=Path, required=True)
    agent.add_argument("--previous", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        op = args.op
        scene = inspect_xml(args.local_scene) if getattr(args, "local_scene", None) else None
        if op == "preset":
            from .catalog import ANALYSIS, MOTION, PRESETS, export_preset

            if (args.name is None) != (args.out is None):
                raise ValueError(
                    "use preset with no arguments, or provide NAME and --out FILE.yaml"
                )
            result = (
                export_preset(args.name, args.out)
                if args.name
                else dict(
                    simulations=PRESETS,
                    motion=MOTION,
                    joint=JOINT_PRESETS,
                    analysis=ANALYSIS,
                    radar=["radar"],
                    signal=["signal", "signal_munich"],
                )
            )
        elif op == "compare":
            result = api.compare_runs(
                args.reference,
                args.candidate,
                expected_sha256=args.expect_sha256,
                candidate_sha256=args.candidate_sha256,
            )
        elif op == "joint":
            result = joint_cli.run(args)
        elif op == "signal":
            result = signal_cli.run(args)
        elif op == "official-uav":
            result = official_uav.run(args)
        elif op == "official":
            result = official_cli.run(args)
        elif op == "corpus":
            result = corpus_cli.run(args)
        elif op == "managed":
            result = managed.run(args)
        elif op == "calibration":
            result = calibration.run(args)
        elif op == "estimation":
            result = ris_estimation.run(args)
        elif op == "physical-task":
            from . import physical_task

            result = physical_task.run_cli(args)
        elif op == "receiver":
            result = receiver_cli.run(args)
        elif op == "ris":
            result = ris_cli.run(args)
        elif op == "sequence":
            from .mobility import generate_sequence, load_plan
            from .ris_calibration import read_panel

            c = load_config(args.path)
            plan = load_plan(args.plan)
            if args.device:
                c.solver.device = args.device
            if args.profile:
                if plan.carriers_hz is not None and plan.carriers_hz != [c.radio.frequency_hz]:
                    raise ValueError("panel profile requires the original carrier")
                c = read_panel(args.profile).apply(c, compensate=False)
            result = generate_sequence(c, plan, args.out, resume=args.resume)
        elif op == "verify-sequence":
            from .mobility import verify_sequence

            result = verify_sequence(args.path)
        elif op == "batch":
            from .batch import generate_batch

            result = generate_batch(
                [load_config(f) for f in args.configs], args.out, resume=args.resume
            )
        elif op == "agent":
            from .agent import execute

            result = execute(args.request, args.out, previous=args.previous)
        elif op == "capabilities":
            result = capabilities()
        elif op == "asset":
            a = inspect_xml(args.path)
            result = dict(asset_sha256=a.digest, geometry=a.geometry, materials=a.materials)
        elif op == "inspect":
            result = (
                load(args.path).metadata["preview"]["summary"]
                if api._kind(args.path) == "bundle"
                else api.verify_run(args.path)
            )
        elif op == "verify":
            result = api.verify_run(args.path, expected_sha256=args.expect_sha256)
        elif op == "replay":
            result = api.replay_run(args.path, args.out, local_scene=scene)
        else:
            c = api.load_request(args.path)
            if args.trajectory_csv:
                if not isinstance(c, SimulationConfig) or not c.uav:
                    raise ValueError("CSV override requires a standalone UAV")
                c.uav.trajectory = Trajectory.from_csv(
                    args.trajectory_csv, max_speed_m_s=c.uav.trajectory.max_speed_m_s
                )
            if op == "generate":
                result = api.run(
                    c,
                    args.out,
                    device=args.device,
                    local_scene=scene,
                    parent=args.parent,
                    resume=args.resume,
                )
            else:
                result = api.preflight(c, device=args.device, local_scene=scene)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if op == "compare" and (
            not result["passed"] or (args.require_reproducible and not result["reproducible"])
        ):
            return 1
        if op == "official" and result.get("pass_tolerance") is False:
            return 1
    except (
        OSError,
        ValueError,
        AssertionError,
        RuntimeError,
        KeyError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        print(f"{args.op} failed | {exc}", file=sys.stderr)
        return 2
    return 0
