"""Command line for shared communication and sensing runs."""

from pathlib import Path

from . import joint


def register(sub):
    actions = sub.add_parser("joint", help="Shared radio, panel and UAV simulation").add_subparsers(
        dest="action", required=True
    )
    for cmd in ("validate", "generate", "inspect", "verify", "replay"):
        p = actions.add_parser(cmd)
        p.add_argument("path", type=Path)
        if cmd in ("validate", "generate"):
            p.add_argument("--device", choices=["cpu", "gpu"])
        else:
            p.add_argument("--expect-sha256")
        if cmd == "verify":
            p.add_argument("--retrace-device", choices=["cpu", "gpu"])
        if cmd in ("generate", "replay"):
            p.add_argument("--out", type=Path, required=True)
        if cmd == "generate":
            p.add_argument("--resume", action="store_true")


def run(args):
    if any(getattr(args, key, None) for key in ("trajectory_csv", "parent", "local_scene")):
        raise ValueError("specify joint trajectories and environment in the joint configuration")
    cmd = args.action if args.op == "joint" else args.op
    expected = getattr(args, "expect_sha256", None)
    if cmd == "replay":
        return joint.replay_joint(args.path, args.out, expected_sha256=expected)
    if cmd in ("inspect", "verify"):
        return joint.verify_joint(
            args.path,
            expected_sha256=expected,
            retrace_device=getattr(args, "retrace_device", None),
        )
    c = joint.load_joint(args.path)
    if args.device:
        if c.rt is None:
            raise ValueError("--device requires a joint Sionna environment")
        c.rt.device = args.device
    if cmd == "validate":
        return joint.validate_joint(c, execution=True)
    return joint.generate_joint(c, args.out, resume=getattr(args, "resume", False))
