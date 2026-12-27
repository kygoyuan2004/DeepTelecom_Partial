"""Managed local simulation, pinned external receipts and bounded instruction grammar."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .bundle import hash_file, read, write
from .managed_audit import audit, check_plan, prior, receipt
from .managed_policy import Budget, ManagedPlan, base_record, compile_plan, restore, restore_base
from .managed_tasks import queue, start, status
from .scenes import canonical, digest


def _paths(parents):
    return tuple(Path(p).absolute() for p in parents)


def base_info(config):
    """An operator reviews the original Generate JSON or a normalized joint base."""
    from .api import preflight

    row = base_record(config)
    return dict(base_sha256=row["sha256"], preflight=preflight(config))


def plan(request, *, parents=(), parent_pin=None, base=None, base_sha256=None, budget=None):
    """Compile and fully resolve a request without starting the solver."""
    approved = None
    if base is not None or base_sha256 is not None:
        if base is None or base_sha256 is None:
            raise ValueError("expected a simulation base and its approved SHA-256")
        approved = base_record(base)
        if approved["sha256"] != base_sha256:
            raise ValueError("base does not match independent approval")
    before = prior(_paths(parents), parent_pin)
    if isinstance(budget, Budget):
        budget = budget.model_dump()
    return compile_plan(request, before, parent_pin, approved, budget)


def _separate(out, parents):
    if any(Path(out).resolve().is_relative_to(Path(p).resolve()) for p in parents):
        raise ValueError("cannot add files to a managed input store")


def _arrays(stage, kind, index):
    folder = Path(stage) / "results" / f"{index:02}"
    if kind == "official":
        from .official import load_official_data

        return {
            part + "/" + key: arr
            for part, fields in load_official_data(folder).items()
            for key, arr in fields.items()
        }
    if kind == "signal":
        from .signals import load_signal_data

        return load_signal_data(folder)
    if kind == "joint":
        from .joint import load_joint_data

        return load_joint_data(folder)
    from .bundle import load

    return load(folder).data


def replay(path, out, *, pin, parents=()):
    """Run the same intent again and compare tensors, excluding run IDs and timings."""
    import numpy as np

    parents = _paths(parents)
    _separate(out, [path, *parents])
    old, _ = audit(path, pin, parents)
    options = {}
    if old["base"] is not None:
        options = dict(
            base=restore_base(old["base"]),
            base_sha256=old["base"]["sha256"],
        )
    new = execute(
        old["request"],
        out,
        parents=parents,
        parent_pin=old["parent_pin"],
        proposed=old,
        budget=old["budget"],
        **options,
    )
    # Recheck both trees after the solve, then compare all numeric outputs.
    verify(path, pin=pin, parents=parents)
    verify(out, pin=new["pin"], parents=parents)
    changed = []
    outside = []
    count = 0
    for i, job in enumerate(old["jobs"]):
        left, right = (_arrays(d, job["kind"], i) for d in (path, out))
        for name in sorted(set(left) | set(right)):
            key = f"{i:02}/{name}"
            count += 1
            if (
                name not in left
                or name not in right
                or left[name].dtype != right[name].dtype
                or left[name].shape != right[name].shape
            ):
                changed.append(key)
                outside.append(key)
                continue
            a, b = left[name], right[name]
            if a.tobytes() == b.tobytes():
                continue
            changed.append(key)
            if a.dtype.kind not in "fc" or not np.allclose(a, b, rtol=2e-6, atol=1e-14):
                outside.append(key)
    return dict(
        origin_pin=pin,
        pin=new["pin"],
        tensors=count,
        changed_tensors=changed,
        within_tolerance=not outside,
        outside_tolerance=outside,
        rtol=2e-6,
        atol=1e-14,
        physical_validation="unvalidated",
    )


def _produce(frozen, stage, parents):
    """Called only in the worker after applying the memory guard."""
    check_plan(frozen, parents, execution=True)
    folder = stage / "results"
    folder.mkdir()
    for i, job in enumerate(frozen["jobs"]):
        target = folder / f"{i:02}"
        obj = restore(job)
        from .api import run as solve

        if job["kind"] == "sample":
            parent = parents[0] / "results" / target.name if parents else None
            rays = folder / "00" if i and obj.solver.backend == "sionna" else None
            solve(obj, target, parent=parent, ray_source=rays)
        else:
            solve(
                obj,
                target,
                device=frozen["budget"]["device"] if job["kind"] == "official" else None,
            )


def _worker(stage, parents, frozen):
    budget = frozen["budget"]
    script = Path(__file__).resolve().with_name("managed_worker.py")
    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(script),
        str(stage),
        str(budget["memory_mib"]),
        digest(canonical(frozen) + b"\n"),
        budget["device"],
        *map(str, parents),
    ]
    environment = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MALLOC_ARENA_MAX="2",
    )
    if budget["device"] == "gpu":
        from .managed_gpu import run_bounded

        code, elapsed = run_bounded(cmd, environment, stage, budget)
    elif sys.platform == "darwin":
        # macOS does not allow this process to lower RLIMIT_AS after the
        # interpreter has reserved a larger address space.  Keep the same
        # budget contract with a supervisor-side RSS monitor instead.
        start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=stage,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        peak_kib = 0
        try:
            while proc.poll() is None:
                try:
                    raw = subprocess.check_output(
                        ["ps", "-o", "rss=", "-p", str(proc.pid)],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                    rss_kib = int(raw) if raw else 0
                except (OSError, ValueError, subprocess.CalledProcessError):
                    rss_kib = 0
                peak_kib = max(peak_kib, rss_kib)
                if rss_kib > budget["memory_mib"] * 1024:
                    proc.kill()
                    proc.wait()
                    raise ValueError("worker RSS memory budget exceeded")
                if time.monotonic() - start > budget["wall_s"]:
                    proc.kill()
                    proc.wait()
                    raise ValueError("worker wall clock budget exceeded")
                time.sleep(0.04)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        code, elapsed = proc.returncode, time.monotonic() - start
    else:
        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=stage,
                env=environment,
                timeout=budget["wall_s"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("worker wall clock budget exceeded") from exc
        code, elapsed = proc.returncode, time.monotonic() - start
    if code:
        failure = stage / "failure.txt"
        detail = failure.read_text(encoding="utf8") if failure.exists() else f"exit {code}"
        raise RuntimeError(f"bounded worker rejected job ({detail})")
    return elapsed


def execute(
    request,
    out,
    *,
    parents=(),
    parent_pin=None,
    base=None,
    base_sha256=None,
    budget=None,
    proposed=None,
    _progress=None,
):
    """Run a managed task. Retain the returned pin independently of the result folder."""
    out = Path(out).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    ancestors = _paths(parents)
    _separate(out, ancestors)
    expected = plan(
        request,
        parents=ancestors,
        parent_pin=parent_pin,
        base=base,
        base_sha256=base_sha256,
        budget=budget,
    )
    if proposed is not None and canonical(expected) != canonical(proposed):
        raise ValueError("intent, profile, budget or source mismatch")
    check_plan(expected, ancestors, execution=True)
    if len(canonical(expected)) + 1 >= expected["budget"]["output_bytes"]:
        raise ValueError("output budget too small even for the plan")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".rf-") as tmp:
        stage = Path(tmp) / "transaction"
        stage.mkdir()
        write(stage / "plan.json", expected)
        if _progress:
            _progress("running")
        elapsed = _worker(stage, ancestors, expected)
        if _progress:
            _progress("verifying")
        if canonical(read(stage / "plan.json")) != canonical(expected):
            raise ValueError("managed plan changed during execution")
        evidence = receipt(stage, expected, ancestors, elapsed)
        record = stage / "receipt.json"
        write(record, evidence)
        pin = hash_file(record)
        # Read the serialized plan and verify all results and ancestors again before publication.
        _, reviewed = audit(stage, pin, ancestors)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        if _progress:
            _progress("publishing", pin=pin)
        stage.rename(out)
    return {"pin": pin, **reviewed}


def verify(path, *, pin, parents=()):
    """Check a complete chain, nearest parent first. No solver invocation requested."""
    _, record = audit(path, pin, _paths(parents))
    return {"pin": pin, **record}


def check_use(path, purpose, *, pin, parents=()):
    record = verify(path, pin=pin, parents=parents)
    from .managed_modalities import decide

    allowed, reason = decide(purpose, [item["available"] for item in record["results"]])
    return dict(
        pin=pin,
        purpose=purpose,
        allowed=allowed,
        reason=reason,
        physical_validation="unvalidated",
        provenance=record["provenance"],
        integrity=record["integrity"],
        execution=record["execution"],
        available=[row["available"] for row in record["results"]],
    )


def explain(path, *, pin, parents=()):
    """Explain the reviewed results. Deltas compare the same scalar summary across arms."""
    frozen, report = audit(path, pin, _paths(parents))
    rows = []
    for job, record in zip(frozen["jobs"], report["results"], strict=True):
        data = record["summary"]
        c = restore(job)
        if job["kind"] == "official":
            peak = data["max_power_dbm"]
            power = f"最大接收功率为 {peak:.5f} dBm。" if peak is not None else "没有检出链路。"
            rows.append(
                dict(
                    condition=f"{c.scene.name} {c.radio.frequency_ghz:g} GHz",
                    metric="max_power_dbm",
                    value=peak,
                    unit="dBm",
                    explanation=f"{data['stations']} 个基站，{data['positions']} 个接收位置，共 {data['valid_paths']} 条有效路径。"
                    + power
                    + "逐径功率按端口取均值，不同站点单独计算。",
                )
            )
            continue
        if job["kind"] == "signal":
            worst = data["max_evm_rms"]
            desc = (
                f"最大恢复 EVM 为 {100 * worst:.6g}%。"
                if worst is not None
                else "未恢复出可评分波形。"
            )
            desc += f"有 {data['receivers_recovered']} 个接收点满足可辨识条件。只对已知扩频码的合成接收实验评分。"
            rows.append(
                dict(
                    condition=f"{c.channel.scene.id} {c.channel.radio.frequency_hz / 1e9:g} GHz",
                    metric="max_evm_rms",
                    value=worst,
                    unit="ratio",
                    explanation=desc,
                )
            )
            continue
        link = c.link if job["kind"] == "joint" else c
        carriers = getattr(getattr(c, "motion", None), "carriers_hz", None)
        frequencies = "、".join(f"{fc / 1e9:g}" for fc in (carriers or [link.radio.frequency_hz]))
        label = f"{frequencies} GHz"
        if link.weather.enabled and link.weather.rain_enabled:
            label += f"，雨强 {link.weather.rain_rate_mm_h:g} mm/h"
        if link.ris:
            control = getattr(getattr(c, "motion", None), "control", "")
            mode = control if control in ("optimal", "band_power") else link.ris.mode
            label += f"，RIS {mode}"
        if job["kind"] == "joint":
            metric, name, unit = "max_coherent_power_dbm", "最大相干接收功率", "dBm"
            detail = f"频响对应 {data['detected_entries']} 个有限功率值，回波含 {data['echo_nonzero']} 个非零采样。"
        elif link.ris:
            metric, name, unit, detail = "selected_dbm", "参考链路接收功率", "dBm", ""
        elif link.uav:
            rows.append(
                dict(
                    condition=label,
                    explanation=(
                        f"{data['stations']} 个站点同时记录 {data['duration_ms']:g} ms 模拟回波，"
                        f"每站 {data['samples']} 点，STFT 形状为 {data['stft_shape']}。"
                    ),
                )
            )
            continue
        else:
            metric, name, unit = "max_gain_db", "最大链路增益", "dB"
            detail = f"有效路径 {data['valid_paths']} 条。"
        value = data[metric]
        message = (
            f"{name}为 {value:.5f} {unit}。"
            if isinstance(value, (float, int))
            else "未检出有效功率。"
        )
        row = dict(
            condition=label, metric=metric, value=value, unit=unit, explanation=message + detail
        )
        if (
            rows
            and isinstance(value, (float, int))
            and isinstance(rows[0].get("value"), (float, int))
        ):
            change = value - rows[0]["value"]
            row.update(
                delta_from_first_db=change,
                explanation=row["explanation"] + f"该统计量较首项变化 {change:+.5f} dB。",
            )
        rows.append(row)
    return dict(
        pin=pin,
        request=frozen["request"],
        controller=frozen["controller"],
        results=rows,
        physical_validation="unvalidated",
        limits="仅解释当前仿真采样。各组最大值可出现在不同位置或时刻，不能据此推断实测增益。",
    )


def register(sub):
    cli = sub.add_parser(
        "managed", help="Bounded CPU or GPU execution with independently pinned receipts"
    )
    modes = cli.add_subparsers(dest="managed_op", required=True)
    modes.add_parser("inspect-base").add_argument("path", type=Path)
    modes.add_parser("schema")
    for action in ("start", "retry", "status"):
        p = modes.add_parser(action)
        p.add_argument("path", type=Path)
        p.add_argument("--plan-sha256", required=True, help="digest retained at queue time")
        if action != "status":
            p.add_argument("--parent", type=Path, action="append", default=[])
    for action in ("plan", "run", "queue", "verify", "use", "explain", "replay"):
        p = modes.add_parser(action)
        p.add_argument(
            "--parent",
            type=Path,
            action="append",
            default=[],
            help="repeat from nearest ancestor to oldest",
        )
        if action in ("verify", "use", "explain", "replay"):
            if action == "replay":
                p.add_argument("--out", type=Path, required=True)
            p.add_argument("path", type=Path)
            if action == "use":
                p.add_argument("purpose")
            p.add_argument(
                "--pin", required=True, help="receipt SHA-256 retained outside the archive"
            )
            continue
        p.add_argument("request")
        p.add_argument("--out", type=Path, required=True)
        if action in ("run", "queue"):
            p.add_argument(
                "--proposal", type=Path, help="exact plan to cross-check against request"
            )
        p.add_argument("--parent-pin")
        p.add_argument("--base", type=Path)
        p.add_argument("--base-sha256")
        for name, field in Budget.model_fields.items():
            if name == "device":
                p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
                continue
            p.add_argument(
                "--" + name.replace("_", "-"), type=field.annotation, default=field.default
            )


def run(args):
    mode = args.managed_op
    if mode == "status":
        return status(args.path, plan_sha256=args.plan_sha256)
    if mode in ("start", "retry"):
        return start(
            args.path, plan_sha256=args.plan_sha256, parents=args.parent, retry=mode == "retry"
        )
    if mode == "schema":
        return ManagedPlan.model_json_schema()
    if mode == "replay":
        return replay(args.path, args.out, pin=args.pin, parents=args.parent)
    if mode == "explain":
        return explain(args.path, pin=args.pin, parents=args.parent)
    if mode == "verify":
        return verify(args.path, pin=args.pin, parents=args.parent)
    if mode == "use":
        return check_use(args.path, args.purpose, pin=args.pin, parents=args.parent)
    if mode == "inspect-base":
        from .api import load_request

        return base_info(load_request(args.path))
    base = None
    if args.base:
        from .api import load_request

        base = load_request(args.base)
    limit = Budget(**{key: getattr(args, key) for key in Budget.model_fields})
    opts = dict(
        parents=args.parent,
        parent_pin=args.parent_pin,
        base=base,
        base_sha256=args.base_sha256,
        budget=limit,
    )
    if mode == "plan":
        _separate(args.out, args.parent)
        frozen = plan(args.request, **opts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            stream.write(canonical(frozen) + b"\n")
        return dict(
            plan_sha256=hash_file(args.out),
            controller=frozen["controller"],
            costs=[job["preflight"] for job in frozen["jobs"]],
            budget=frozen["budget"],
        )
    if args.proposal is not None and args.proposal.stat().st_size > 2_000_000:
        raise ValueError("managed proposal above 2 MB")
    proposed = read(args.proposal) if args.proposal else None
    if args.proposal is not None and not isinstance(proposed, dict):
        raise ValueError("managed proposal must be a complete plan object")
    action = queue if mode == "queue" else execute
    return action(args.request, args.out, **opts, proposed=proposed)
