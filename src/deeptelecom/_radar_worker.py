"""Fresh interpreter boundary for multi-block Windows LLVM jobs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # With -I the invoked file's sibling package can be in a checkout or wheel.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deeptelecom.bundle import hash_file
from deeptelecom.scenes import digest

_JIT_FAILURE = b"jit_llvm_compile(): could not resolve symbol:"


def _count(path):
    return sum(1 for p in path.glob("*.receipt.json") if p.is_file())


def execute(path, blocks, resume):
    """Retry only a recognized native JIT abort, never a validation or solver error."""
    source = path / "request.json"
    fingerprint = hash_file(source)
    env = path / "environment"
    before = _count(env)
    if before > blocks:
        raise ValueError("radar worker input or receipts changed")
    attempts = []
    stalls = 0
    for _ in range(blocks + 3):
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            str(source.resolve()),
            fingerprint,
            str(int(resume)),
        ]
        child = subprocess.run(cmd, capture_output=True, check=False)
        count = _count(env)
        last = attempts[-1]["completed"] if attempts else before
        if not last <= count <= blocks or hash_file(source) != fingerprint:
            raise ValueError("radar worker input or receipts changed")
        if child.returncode == 0 and count == blocks:
            return {
                "method": "isolated-windows-llvm-v1",
                "resumed_from": before,
                "recoveries": attempts,
            }
        if _JIT_FAILURE not in child.stderr or child.returncode == 0:
            error = child.stderr.decode("utf-8", "replace").strip()[-1200:]
            raise RuntimeError(f"radar RT worker failed ({child.returncode}): {error}")
        stalls = 0 if count > last else stalls + 1
        attempts.append(
            dict(
                completed=count,
                exit_code=child.returncode,
                stderr_sha256=digest(child.stderr),
                reason="jit_llvm_compile unresolved symbol",
            )
        )
        if stalls >= 2:
            break
        resume = True
    raise RuntimeError(
        "repeated Windows LLVM abort. Verified shards remain resumable with --resume"
    )


def check_receipt(receipt, blocks):
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {"method", "resumed_from", "recoveries"}
        or receipt["method"] != "isolated-windows-llvm-v1"
    ):
        raise ValueError("invalid radar worker policy")
    start = receipt["resumed_from"]
    attempts = receipt["recoveries"]
    if (
        type(start) is not int
        or not 0 <= start <= blocks
        or not isinstance(attempts, list)
        or len(attempts) > blocks + 2
    ):
        raise ValueError("invalid radar worker attempts")
    stalled = False
    for a in attempts:
        if (
            not isinstance(a, dict)
            or set(a) != {"completed", "exit_code", "stderr_sha256", "reason"}
            or type(a["completed"]) is not int
            or not start <= a["completed"] <= blocks
            or type(a["exit_code"]) is not int
            or a["exit_code"] == 0
            or a["reason"] != "jit_llvm_compile unresolved symbol"
            or not isinstance(a["stderr_sha256"], str)
            or len(a["stderr_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in a["stderr_sha256"])
        ):
            raise ValueError("invalid radar worker recovery record")
        if stalled and a["completed"] == start:
            raise ValueError("radar worker would have aborted after two consecutive stalls")
        stalled = a["completed"] == start
        start = a["completed"]


def _worker(filename, fingerprint, resume):
    from deeptelecom.batch import generate_batch
    from deeptelecom.radar import _prepare, parse_radar

    request = Path(filename)
    raw = request.read_bytes()
    if request.name != "request.json" or digest(raw) != fingerprint or resume not in ("0", "1"):
        raise ValueError("unexpected radar worker input")
    c = parse_radar(raw, is_json=True)
    if c.rt.device != "cpu":
        raise ValueError("LLVM worker only supports CPU requests")
    _, _, specs = _prepare(c, True)
    generate_batch(specs, request.parent / "environment", resume=resume == "1")


if __name__ == "__main__":
    _worker(*sys.argv[1:])
