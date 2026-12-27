"""Recoverable local jobs. The control log is separate from immutable solver artifacts."""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .bundle import hash_file
from .joint_artifacts import emit_json
from .managed_audit import _read_json, _regular, check_plan
from .managed_policy import restore_base
from .scenes import canonical, digest


@contextmanager
def _lock(folder):
    key = folder / "runner.lock"
    _regular(key)
    with key.open("r+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_NB | fcntl.LOCK_EX)
        except OSError as exc:
            raise BlockingIOError("task already has an active runner") from exc
        yield


def _move(folder, state, phase, **extra):
    event = dict(phase=phase, utc=datetime.now(UTC).isoformat(), attempt=state["attempt"], **extra)
    state["history"].append(event)
    state["phase"] = phase
    emit_json(folder / "task.json", state)


def queue(request, out, *, proposed=None, **options):
    """Check the submitted intent now. The same policy runs again at start / retry."""
    from .managed import _separate, plan

    folder = Path(out).absolute()
    _separate(folder, options.get("parents", ()))
    frozen = plan(request, **options)
    if proposed is not None and canonical(proposed) != canonical(frozen):
        raise ValueError("intent, profile, budget or source mismatch")
    folder.mkdir(parents=True)
    emit_json(folder / "plan.json", frozen)
    with (folder / "runner.lock").open("xb") as handle:
        handle.write(b"0")
    state = dict(
        schema_id="managed-task-v1",
        task_id=uuid4().hex,
        attempt=0,
        plan_sha256=hash_file(folder / "plan.json"),
        history=[],
    )
    _move(folder, state, "queued")
    return state


def _read_task(folder, expected):
    _regular(folder, True)
    state = _read_json(folder / "task.json", 1_000_000)
    plan = _read_json(folder / "plan.json", 2_000_000)
    pin = hash_file(folder / "plan.json")
    if (
        not expected
        or expected != pin
        or state["plan_sha256"] != pin
        or digest(canonical(plan) + b"\n") != pin
    ):
        raise ValueError("task does not match the approved plan SHA-256")
    if (
        state["schema_id"] != "managed-task-v1"
        or not isinstance(state["history"], list)
        or not state["history"]
        or state["history"][-1]["phase"] != state["phase"]
        or state["history"][-1]["attempt"] != state["attempt"]
        or type(state["attempt"]) is not int
        or state["attempt"] < 0
    ):
        raise ValueError("invalid task status")
    return plan, state


_ACTIVE = {"checking", "running", "verifying", "publishing"}


def status(path, *, plan_sha256):
    """Snapshot of the local control log. Use managed verify with a separate pin for evidence."""
    folder = Path(path).absolute()
    frozen, state = _read_task(folder, plan_sha256)
    if state["phase"] in _ACTIVE:
        try:
            with _lock(folder):
                _, state = _read_task(folder, plan_sha256)
                if state["phase"] in _ACTIVE:
                    state["phase"] = "interrupted"
        except BlockingIOError:
            pass
    return dict(**state, device=frozen["budget"]["device"], receipt_verified=False)


def _category(err):
    message = str(err).lower()
    for word in (
        "gpu memory",
        "wall clock",
        "memory",
        "budget",
        "changed",
        "ancestor",
        "approval",
        "authorize",
        "gpu",
        "pin",
        "mismatch",
        "stale",
    ):
        if word in message:
            return word.replace(" ", "_")
    return "execution"


def start(path, *, plan_sha256, parents=(), retry=False):
    """Single-runner transaction. Retry never changes the plan or trusts an unsealed tree."""
    from .managed import _paths, _separate, execute, verify

    folder = Path(path).absolute()
    _regular(folder, True)
    parents = _paths(parents)
    _separate(folder, parents)
    target = folder / "result"
    with _lock(folder):
        plan, state = _read_task(folder, plan_sha256)
        phase = state["phase"]
        if (not retry and phase != "queued") or (retry and phase not in _ACTIVE | {"failed"}):
            raise ValueError("wrong task phase for start or retry")
        if target.exists() or target.is_symlink():
            if phase != "publishing":
                raise ValueError("existing task result requires independent verification")
            # The original runner may have stopped just after the atomic rename.
            pin = state["history"][-1]["pin"]
            receipt = verify(target, pin=pin, parents=parents)
            if receipt["plan_sha256"] != plan_sha256:
                raise ValueError("different plan committed to task result")
            state["pin"] = pin
            _move(folder, state, "succeeded", recovered_commit=True, pin=pin)
            return receipt
        if phase in _ACTIVE:
            _move(folder, state, "interrupted")
        state["attempt"] += 1
        _move(folder, state, "checking")
        try:
            check_plan(plan, parents, execution=True)
            kwargs = {}
            if plan["base"] is not None:
                kwargs = dict(base=restore_base(plan["base"]), base_sha256=plan["base"]["sha256"])

            def progress(phase, **values):
                if hash_file(folder / "plan.json") != plan_sha256:
                    raise ValueError("queued plan changed while running")
                _move(folder, state, phase, **values)

            receipt = execute(
                plan["request"],
                target,
                parents=parents,
                parent_pin=plan["parent_pin"],
                proposed=plan,
                budget=plan["budget"],
                _progress=progress,
                **kwargs,
            )
        except Exception as exc:
            if not target.exists():
                _move(folder, state, "failed", exception=type(exc).__name__, reason=_category(exc))
            raise
        state["pin"] = receipt["pin"]
        _move(folder, state, "succeeded", pin=receipt["pin"])
        return receipt
