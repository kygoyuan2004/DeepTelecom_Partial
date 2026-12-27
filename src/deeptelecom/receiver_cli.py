"""Command-line access to joint QPSK receiver evaluation."""

from pathlib import Path

from .receiver import ReceiverConfig, evaluate_receiver, verify_receiver


def register(sub):
    p = sub.add_parser("receiver", help="Per-tone QPSK receiver evaluation")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("evaluate", help="Equalize a verified joint run")
    a.add_argument("joint", type=Path)
    a.add_argument("--tx", required=True, help="desired base station")
    a.add_argument("--rx", required=True, help="receiving terminal")
    a.add_argument("--method", choices=("siso", "zf", "mmse"), default="mmse")
    a.add_argument("--csi", choices=("perfect", "ls"), default="perfect")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--expect-sha256", help="pinned joint.json SHA-256")
    a = actions.add_parser("verify", help="Replay and verify QPSK decisions and metrics")
    a.add_argument("joint", type=Path)
    a.add_argument("result", type=Path)
    a.add_argument("--expect-sha256", help="pinned receiver.json SHA-256")


def run(args):
    if args.action == "evaluate":
        request = ReceiverConfig(tx=args.tx, rx=args.rx, method=args.method, csi=args.csi)
        return evaluate_receiver(args.joint, request, args.out, expected_sha256=args.expect_sha256)
    return verify_receiver(args.joint, args.result, expected_sha256=args.expect_sha256)
