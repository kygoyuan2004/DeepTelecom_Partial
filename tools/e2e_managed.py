"""Exercise both CLI paths on an original Generate export in a clean SDK interpreter.

The operator supplies the reviewed JSON digest independently. No packaged scripts
are imported. This audit never enables GPU access, contacts a model, or uploads data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

NAME = "官网城市仿真"
CHILD = "保持几何条件，将载频修改为28GHz"
MID = "bc242620871b76711ad329bf0b903bb03cb5a56a043d2ed427f3bb50f3102abd"
MINI = "0b2219582da54b1eb5a74818c19bec252012d772e0d4d961ecb99a40dbdf8a7d"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def save(path, data):
    with Path(path).open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def stage_source(source, digest, out):
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as z:
            rows = [f for f in z.infolist() if f.filename == "config.json"]
            require(len(rows) == 1 and rows[0].file_size <= 750000, "ambiguous city package")
            raw = z.read(rows[0])
    else:
        require(source.stat().st_size <= 750000, "large input")
        raw = source.read_bytes()
    require(sha(raw) == digest, "unreviewed city file")
    (out / "config.json").write_bytes(raw)
    if source.suffix.lower() == ".zip":
        shutil.copyfile(source, out / "city.zip")
        return "city.zip"
    return "config.json"


class Session:
    def __init__(self, root, python):
        self.root = root
        self.python = str(python.absolute())
        self.log = []
        self.env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        (root / "calls").mkdir()

    def __call__(self, name, *args, deny=None, without_gpu=False):
        cmd = [self.python, "-I", "-X", "utf8", "-m", "deeptelecom", *map(str, args)]
        env = self.env.copy()
        if without_gpu:
            env.pop("DEEPTELECOM_GPU", None)
        start = time.perf_counter()
        completed = subprocess.run(
            cmd, cwd=self.root, stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=300
        )
        elapsed = time.perf_counter() - start
        out = self.root / "calls" / name
        out.with_suffix(".out").write_bytes(completed.stdout)
        out.with_suffix(".err").write_bytes(completed.stderr)
        error = completed.stderr.decode("utf8", "replace")
        entry = dict(
            name=name,
            arguments=cmd[6:],
            without_gpu_permission=without_gpu,
            returncode=completed.returncode,
            elapsed_s=elapsed,
            stdout_sha256=sha(completed.stdout),
            stderr_sha256=sha(completed.stderr),
        )
        self.log.append(entry)
        with (self.root / "commands.jsonl").open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if deny:
            require(
                completed.returncode == 2 and deny.lower() in error.lower(),
                f"{name} did not reject with {deny!r}. {error[-500:]}",
            )
            entry["rejected_for"] = deny
            return True
        require(completed.returncode == 0, f"{name} failed. {error[-500:]}")
        return json.loads(completed.stdout.decode("utf8"))


def _run(source, digest, device, out, python):
    src = stage_source(source, digest, out)
    agent = Session(out, python)
    gpu = device == "gpu"
    limits = ["--device", device, "--memory-mib", "4096"]
    if gpu:
        require(os.getenv("DEEPTELECOM_GPU") == "1", "GPU permission required")
        limits += ["--gpu-memory-mib", "6144"]
    opts = ["--base", src, "--base-sha256", digest, *limits]
    checked = agent("inspect", "managed", "inspect-base", src)
    require(checked["base_sha256"] == digest, "source bytes changed")
    flight = checked["preflight"]
    require(
        flight["positions"] == 5
        and flight["frequency_hz"] == 3.5e9
        and flight["path_rays"] == 1000000,
        "unexpected case",
    )
    direct = agent("manual", "generate", src, "--device", device, "--out", "direct")
    agent("manual_verify", "verify", "direct", "--expect-sha256", direct["metadata_sha256"])
    plan = agent("plan", "managed", "plan", NAME, *opts, "--out", "plan.json")
    planned = read(out / "plan.json")
    require(plan["plan_sha256"] == file_sha(out / "plan.json"), "plan digest mismatch")
    require(planned["jobs"][0]["preflight"]["device"] == device, "wrong plan device")
    # Independent negative controls. None may emit a result directory.
    rejected = []

    def reject(label, *arguments, reason):
        agent(label, "managed", *arguments, deny=reason)
        rejected.append(label)

    reject("unknown", "plan", "生成海底声学信道", "--out", "denied", reason="unsupported")
    reject(
        "overbudget", "run", NAME, *opts, "--max-rays", "999999", "--out", "denied", reason="budget"
    )
    reject(
        "wrong_approval",
        "plan",
        NAME,
        "--base",
        src,
        "--base-sha256",
        "0" * 64,
        "--out",
        "denied",
        reason="approval",
    )
    reject(
        "silent_weather",
        "plan",
        NAME + "，雨强25mm/h",
        *opts,
        "--out",
        "denied",
        reason="supports only",
    )
    for label, kwargs in (("scene", {"geometry": "0" * 64}), ("material", {"materials": "1" * 64})):
        alternative = read(out / "plan.json")
        alternative["jobs"][0]["scene"].update(kwargs)
        save(out / (label + ".json"), alternative)
        reject(
            label,
            "run",
            NAME,
            *opts,
            "--proposal",
            label + ".json",
            "--out",
            "denied",
            reason="mismatch",
        )
    reject(
        "intent",
        "run",
        NAME + "，种子18",
        *opts,
        "--proposal",
        "plan.json",
        "--out",
        "denied",
        reason="mismatch",
    )
    if gpu:
        short = [
            "--base",
            src,
            "--base-sha256",
            digest,
            "--device",
            "gpu",
            "--memory-mib",
            "4096",
            "--gpu-memory-mib",
            "128",
        ]
        reject("vram", "run", NAME, *short, "--out", "denied", reason="gpu memory budget exceeded")
    require(not (out / "denied").exists(), "rejected job published a result")
    task = agent(
        "queue", "managed", "queue", NAME, *opts, "--proposal", "plan.json", "--out", "root"
    )
    plan_pin = task["plan_sha256"]
    require(plan_pin == plan["plan_sha256"], "queue changed the plan")
    work = ["root", "--plan-sha256", plan_pin]
    require(agent("before", "managed", "status", *work)["phase"] == "queued", "queue status")
    if gpu:
        agent("permission", "managed", "start", *work, without_gpu=True, deny="authorize GPU")
        require(agent("failed", "managed", "status", *work)["phase"] == "failed", "host denial")
        rejected.append("permission")
    job = agent("launch", "managed", "retry" if gpu else "start", *work)
    pin = job["pin"]
    state = agent("status", "managed", "status", *work)
    require(state["phase"] == "succeeded" and state["pin"] == pin, "completion marker")
    target = "root/result"
    args = [target, "--pin", pin]
    require(agent("verified", "managed", "verify", *args) == job, "receipt is not reproducible")
    explanation = agent("explain", "managed", "explain", *args)
    allowed = agent("use", "managed", "use", target, "功率", "--pin", pin)
    denied = agent("deployment", "managed", "use", target, "实网部署", "--pin", pin)
    require(allowed["allowed"] and not denied["allowed"], "purpose check")
    require(job["physical_validation"] == "unvalidated" and job["device"] == device, "false claim")
    require(job["results"][0]["summary"]["valid_paths"] == direct["valid_paths"], "path count")
    require(job["results"][0]["request_sha256"] == digest, "unexpected resolved request")
    reject("wrong_pin", "verify", target, "--pin", "0" * 64, reason="trusted pin")
    shutil.copytree(out / target, out / "tamper")
    with (out / "tamper/results/00/summary.csv").open("ab") as f:
        f.write(b"unreviewed\n")
    reject("tamper", "verify", "tamper", "--pin", pin, reason="payload")
    # Run the parent-dependent change as a task. Removing its actual input must
    # cause rejection. Retry may supply that input but may never change the plan.
    parents = ["--parent", target, "--parent-pin", pin]
    child_queue = agent(
        "follow_queue", "managed", "queue", CHILD, *parents, *limits, "--out", "child"
    )
    child_work = ["child", "--plan-sha256", child_queue["plan_sha256"]]
    reject("missing_parent", "start", *child_work, reason="ancestor")
    absent = agent("follow_failure", "managed", "status", *child_work)
    require(
        absent["phase"] == "failed" and not (out / "child/result").exists(), "failed task published"
    )
    child = agent("follow_retry", "managed", "retry", *child_work, "--parent", target)
    end = agent("follow_status", "managed", "status", *child_work)
    require(end["phase"] == "succeeded" and end["attempt"] == 2, "recovery failed")
    child_ref = ["child/result", "--pin", child["pin"], "--parent", target]
    require(agent("follow_verify", "managed", "verify", *child_ref) == child, "chain verification")
    child_read = agent("follow_explain", "managed", "explain", *child_ref)
    require(child["parent_pin"] == pin, "parent mismatch")
    current = read(out / "child/result/results/00/resolved_config.json")
    before = read(out / target / "results/00/resolved_config.json")
    before["radio"]["frequency_ghz"] = 28
    require(current == before, "follow-up changed more than the frequency")
    reject(
        "invalid_pair",
        "replay",
        "child/result",
        "--pin",
        child["pin"],
        "--parent",
        "tamper",
        "--out",
        "denied",
        reason="payload",
    )
    replay = agent("replay", "managed", "replay", *args, "--out", "replay")
    require(replay["within_tolerance"] and replay["tensors"] >= 19, "replay outside tolerance")
    again = agent("replay_verify", "managed", "verify", "replay", "--pin", replay["pin"])
    require(again["results"][0]["run_id"] != job["results"][0]["run_id"], "reused run identity")
    child_dir = target + "/results/00"
    comparison = agent(
        "compare",
        "compare",
        "direct",
        child_dir,
        "--expect-sha256",
        direct["metadata_sha256"],
        "--candidate-sha256",
        job["results"][0]["metadata_sha256"],
        "--require-reproducible",
    )
    require(
        comparison["passed"] and comparison["reproducible"] and comparison["same_input_bytes"],
        "manual / managed comparability",
    )
    cached = [
        file_sha(out / root / "summary.csv") for root in ("direct", child_dir, "replay/results/00")
    ]
    require(len(set(cached)) == 1, "different summary bytes")
    env = read(out / child_dir / "metadata.json")["runtime"]
    require(env["device"] == ("cuda" if gpu else "cpu"), "wrong solver device")
    require(not (out / "denied").exists() and not list(out.rglob(".rf-*")), "orphan staging tree")
    return dict(
        schema_id="deeptelecom-dual-entry-audit-v1",
        device=device,
        config_sha256=digest,
        generator_sha256=env["source_sha256"],
        dependencies=env["dependencies"],
        solver_device=env["device"],
        input_kind="zip" if src.endswith("zip") else "config.json",
        E2E_02="PASS",
        E2E_02_scope="CLI and deterministic controller only. Real Codex calls are evidenced separately.",
        E2E_03="PASS",
        physical_validation="unvalidated",
        request=NAME,
        controller=job["controller"],
        model_evaluation="NOT_RUN",
        interpretation=explanation,
        decision=dict(power=allowed["allowed"], deployment=denied["allowed"]),
        original=dict(receipt=job, phases=[e["phase"] for e in state["history"]]),
        child=dict(
            request=CHILD,
            receipt=child,
            explanation=child_read,
            changed=["radio.frequency_ghz"],
            phases=[e["phase"] for e in end["history"]],
        ),
        negative_controls=rejected,
        replay=replay,
        manual=direct,
        manual_vs_managed=comparison,
        summary_sha256=cached[0],
        commands=agent.log,
        session_log_sha256=file_sha(out / "commands.jsonl"),
        scope="Fixed user inputs exercising the installed CLI. The built-in planner uses a bounded grammar. No independent model or external measurement validation.",
    )


def run(source, digest, device, out, python, evidence=None):
    if evidence is not None and evidence.exists():
        raise FileExistsError(evidence)
    out.mkdir(parents=True)
    try:
        result = _run(source, digest, device, out, python)
    except Exception as exc:
        save(
            out / "failure.json", dict(status="FAIL", error_type=type(exc).__name__, error=str(exc))
        )
        raise
    save(out / "audit.json", result)
    if evidence is not None:
        save(evidence, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config-sha256", choices=(MID, MINI), default=MID)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sdk-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--evidence", type=Path)
    a = parser.parse_args()
    r = run(a.source, a.config_sha256, a.device, a.out, a.sdk_python, a.evidence)
    print(
        json.dumps(
            dict(
                status=[r["E2E_02"], r["E2E_03"]],
                device=a.device,
                calls=len(r["commands"]),
                fault_count=len(r["negative_controls"]),
                tensors=r["replay"]["tensors"],
                audit_sha256=file_sha(a.out / "audit.json"),
            )
        )
    )
