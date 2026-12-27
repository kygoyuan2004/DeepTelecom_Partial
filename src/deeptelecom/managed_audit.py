"""Review managed results against the pinned output bytes and the approved intent."""

from __future__ import annotations

import math
import re
import stat
from pathlib import Path

import numpy as np

from .bundle import RAW, hash_file, load, read
from .managed_modalities import available_uses as _uses
from .managed_policy import ManagedPlan, compile_plan, restore
from .scenes import canonical, digest


def _regular(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
    ):
        raise ValueError("managed store requires real directories and regular files")
    return info.st_size


def _tree(stage, limit):
    files = {}
    total = 0
    _regular(stage, True)
    for path in stage.rglob("*"):
        if path.is_dir():
            _regular(path, True)
            continue
        size = _regular(path)
        if path == stage / "receipt.json":
            continue
        total += size
        if total > limit:
            raise ValueError("output byte budget exceeded")
        files[path.relative_to(stage).as_posix()] = hash_file(path)
    return {
        "payload_sha256": digest(canonical(files)),
        "payload_bytes": total,
        "file_count": len(files),
    }


def _read_json(path, bound):
    if _regular(path) > bound:
        raise ValueError("oversized managed metadata")
    value = read(path)
    if not isinstance(value, dict):
        raise ValueError("expected managed JSON object")
    return value


def _reference(path, result):
    return {
        "run_id": result.manifest["run_id"],
        "manifest_sha256": hash_file(path / "run_manifest.json"),
    }


def _sample(plan, index, stage, parents):
    job = plan["jobs"][index]
    name = f"{index:02}"
    root = stage / "results"
    path = root / name
    data = load(path)
    m = data.manifest
    if (
        canonical(data.config.model_dump()) != canonical(job["config"])
        or m["scene"] != job["scene"]
        or m["environment"]["source_sha256"] != plan["source_sha256"]
        or m["environment"]["device"] != ("cuda" if plan["budget"]["device"] == "gpu" else "cpu")
    ):
        raise ValueError("sample outside approved configuration, scene or source")
    parent = parents[0] / "results" / name if parents else None
    parent_ref = _reference(parent, load(parent)) if parent else None
    if m["parent"] != parent_ref:
        raise ValueError("sample parent mismatch")
    expected_cache = None
    if data.config.solver.backend == "sionna":
        source = root / "00" if index else parent
        if source is not None:
            prior = load(source)
            if prior.manifest["ray_key"] == m["ray_key"]:
                expected_cache = _reference(source, prior)
                for key in RAW:
                    a, b = data.data[key], prior.data[key]
                    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                        raise ValueError("cached rays differ from their registered source")
    if m["cache"] != expected_cache:
        raise ValueError("raw ray reuse mismatch")
    return data.data, dict(
        kind="sample",
        **_reference(path, data),
        cache=m["cache"],
        parent=m["parent"],
        summary=data.metadata["preview"]["summary"],
    )


def _link_checks(d, config):
    """Cross-check communication/sensing clocks, field sums and dBm independently."""
    c = config["link"]
    tx = np.array(
        [
            item["power_dbm"] if item["power_dbm"] is not None else c["radio"]["power_dbm"]
            for item in c["transmitters"]
        ]
    )
    h = d["cfr"]
    y = d["echo"]
    t = np.arange(h.shape[1]) / config["motion"]["rate_hz"]
    echo_clock = np.arange(y.shape[-1]) / config["radar_rate_hz"]
    if (
        not np.allclose(t, d["time_s"], rtol=0, atol=1e-12)
        or not np.allclose(echo_clock, d["echo_time_s"], rtol=0, atol=1e-12)
        or not np.allclose(t, echo_clock[d["frame_sample"]], rtol=0, atol=1e-12)
    ):
        raise ValueError("joint communication and sensing clocks disagree")
    fields = d["direct_cfr"] + d["ris_cfr"] + d["specular_cfr"] + d["scatter_cfr"].sum(axis=2)
    # Cancellation may leave a null even when components are individually large.
    if not np.allclose(h, fields, rtol=1e-10, atol=1e-14):
        raise ValueError("joint components do not add coherently")
    with np.errstate(divide="ignore"):
        power = tx[None, None, None, None, :, None, None] + 20 * np.log10(abs(h))
    echo = abs(y * 10 ** (tx[None, :, None] / 20)) ** 2
    if not np.allclose(d["coherent_power_dbm"], power, rtol=0, atol=1e-9) or not np.allclose(
        d["echo_power_mw"], echo, rtol=1e-10, atol=1e-30
    ):
        raise ValueError("joint dBm or echo power inconsistent with transmit power")


def _official(plan, job, path):
    from .api import load_data
    from .official import load_official

    pin = hash_file(path / "metadata.json")
    report = read(path / "metadata.json")
    expected_device = "cuda" if plan["budget"]["device"] == "gpu" else "cpu"
    if (
        canonical(load_official(path).model_dump()) != canonical(job["config"])
        or (path / "config.json").read_bytes() != job["raw_json"].encode("utf8")
        or report["assets"] != job["scene"]
        or report["runtime"]["source_sha256"] != plan["source_sha256"]
        or report["runtime"]["device"] != expected_device
        or report["preflight"]["device"] != plan["budget"]["device"]
    ):
        raise ValueError("city result outside approved request, scene, runtime or source")
    groups = load_data(path, expected_sha256=pin)
    d = groups["channels.npz"]
    a = d["a"].astype(complex)
    gain = 10 * np.log10(np.mean(np.sum(abs(a) ** 2, axis=-1), axis=(1, 3)) + 1e-30)
    tx = np.asarray([st["power_dbm"] for st in job["config"]["base_stations"]])
    power = gain + tx[None, :]
    valid = d["linked"]
    if not np.allclose(gain, d["path_gain_db"], rtol=0, atol=0.0001) or not np.allclose(
        power, d["received_power_dbm"], rtol=0, atol=0.0001
    ):
        raise ValueError("city incoherent path or received power check failed")
    summary = dict(
        positions=len(valid),
        stations=len(tx),
        linked_pairs=int(valid.sum()),
        valid_paths=int(d["valid"].sum()),
        map_present="coverage.npz" in groups,
        max_power_dbm=float(power[valid].max()) if valid.any() else None,
        max_gain_db=float(gain[valid].max()) if valid.any() else None,
        best_power_tx=d["best_power_tx"].tolist(),
    )
    modes = ["inspect", "power", "coverage", "cir", "delay"]
    if summary["map_present"]:
        modes.append("radio-map")
    return dict(
        kind="official",
        run_id=report["run_id"],
        metadata_sha256=pin,
        manifest_sha256=hash_file(path / "run_manifest.json"),
        request_sha256=report["config_sha256"],
        cache=None,
        summary=summary,
        available=modes,
    )


def _signal(plan, job, path):
    from .signals import verify_signal

    pin = hash_file(path / "signal.json")
    report = verify_signal(path, expected_sha256=pin)
    env = report["runtime"]
    if (
        canonical(read(path / "request.json")) != canonical(job["config"])
        or report["budget"] != {**job["preflight"], "assets": job["scene"]}
        or env["device"] != ("cuda" if plan["budget"]["device"] == "gpu" else "cpu")
        or env["source_sha256"] != plan["source_sha256"]
    ):
        raise ValueError("signal result outside approved channel, waveform or device")
    rows = report["metrics"]
    values = [s["evm_rms"] for row in rows.values() for s in row["sources"].values()]
    n = sum(row["status"] == "ok" for row in rows.values())
    modes = ["inspect", "iq", "cfr"]
    if n == len(rows):
        modes.extend(["coded-recovery", "pilot-estimation"])
    summary = dict(
        receivers_recovered=n,
        receivers=len(rows),
        max_evm_rms=max(values, default=None),
        payload_samples=report["budget"]["payload_samples"],
        waveform_source=report["budget"]["source"],
    )
    return dict(
        kind="signal",
        manifest_sha256=pin,
        data_sha256=report["data_sha256"],
        request_sha256=report["request_sha256"],
        cache=None,
        summary=summary,
        available=modes,
    )


def _joint(job, path, source):
    from .joint import load_joint_data

    if canonical(read(path / "request.json")) != canonical(job["config"]):
        raise ValueError("joint result outside approved configuration")
    pin = hash_file(path / "joint.json")
    report = read(path / "joint.json")
    manifest = read(path / "run_manifest.json")
    expected = "cuda" if (job["config"]["rt"] or {}).get("device") == "gpu" else "cpu"
    if (
        manifest["scene"] != job["scene"]
        or report["runtime"]["device"] != expected
        or report["runtime"]["source_sha256"] != source
    ):
        raise ValueError("joint result produced by a different source")
    if report["physical_validation"] != "unvalidated":
        raise ValueError("unsupported validation claim")
    d = load_joint_data(path, expected_sha256=pin)
    h, p, y = d["cfr"], d["coherent_power_dbm"], d["echo"]
    if (
        list(h.shape) != list(report["cfr_shape"])
        or list(y.shape) != list(report["echo_shape"])
        or p.shape != h.shape
        or not np.isfinite(h).all()
        or not np.isfinite(y).all()
        or not np.all(np.isfinite(p) | np.isneginf(p))
    ):
        raise ValueError("joint dimensions or signal values changed")
    _link_checks(d, job["config"])
    summary = dict(
        cfr_shape=list(h.shape),
        echo_shape=list(y.shape),
        max_coherent_power_dbm=float(p.max()) if np.isfinite(p).any() else None,
        detected_entries=int(np.isfinite(p).sum()),
        echo_nonzero=int(np.count_nonzero(y)),
    )
    return d, dict(
        kind="joint",
        manifest_sha256=pin,
        data_sha256=report["data_sha256"],
        request_sha256=report["request_sha256"],
        cache=None,
        summary=summary,
    )


def receipt(stage, plan, parents, wall_s):
    """All statements except elapsed time are independently derived on review."""
    budget = plan["budget"]
    if (
        not isinstance(wall_s, float)
        or not math.isfinite(wall_s)
        or not 0 < wall_s <= budget["wall_s"]
    ):
        raise ValueError("wall clock budget exceeded")
    tree = _tree(stage, budget["output_bytes"])
    if set(p.name for p in stage.iterdir()) - {
        "plan.json",
        "receipt.json",
        "results",
        "worker.json",
    }:
        raise ValueError("extra file in managed result")
    worker = _read_json(stage / "worker.json", 2048)
    if budget["device"] == "gpu":
        from .managed_gpu import validate_worker

        validate_worker(worker, budget)
    elif worker not in (
        {"guard": "linux-rlimit-as"},
        {"guard": "windows-job-commit"},
        {"guard": "darwin-rlimit-as"},
        {"guard": "darwin-rusage-postcheck"},
    ):
        raise ValueError("unknown worker resource guard")
    results = stage / "results"
    if sorted(p.name for p in results.iterdir()) != [f"{i:02}" for i in range(len(plan["jobs"]))]:
        raise ValueError("missing or extra managed job")
    rows = []
    for i, job in enumerate(plan["jobs"]):
        if job["kind"] == "signal":
            rows.append(_signal(plan, job, results / f"{i:02}"))
            continue
        if job["kind"] == "official":
            rows.append(_official(plan, job, results / f"{i:02}"))
            continue
        if job["kind"] == "joint":
            d, row = _joint(job, results / f"{i:02}", plan["source_sha256"])
        else:
            d, row = _sample(plan, i, stage, parents)
        rows.append(dict(**row, available=_uses(d, restore(job))))
    return dict(
        schema_id="managed-receipt-v1",
        plan_sha256=hash_file(stage / "plan.json"),
        parent_pin=plan["parent_pin"],
        controller=plan["controller"],
        provenance="simulation",
        integrity="PASS",
        internal_consistency="PASS",
        execution="policy passed",
        physical_validation="unvalidated",
        uses="simulation only",
        worker_guard=worker["guard"],
        device=budget["device"],
        resource_record=worker,
        worker_wall_s=wall_s,
        **tree,
        results=rows,
    )


def audit(path, pin, parents):
    path = Path(path)
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("an independently retained receipt pin is required")
    _regular(path, True)
    record = path / "receipt.json"
    size = _regular(record)
    if size > 1_000_000 or hash_file(record) != pin:
        raise ValueError("receipt does not match trusted pin")
    r = _read_json(record, 1_000_000)
    p = path / "plan.json"
    frozen = _read_json(p, 2_000_000)
    if hash_file(p) != r["plan_sha256"]:
        raise ValueError("plan changed")
    check_plan(frozen, parents)
    tree = _tree(path, frozen["budget"]["output_bytes"])
    if tree["payload_bytes"] + size > frozen["budget"]["output_bytes"]:
        raise ValueError("output byte budget exceeded")
    if not all(r[k] == v for k, v in tree.items()):
        raise ValueError("payload changed")
    if canonical(receipt(path, frozen, parents, r["worker_wall_s"])) != canonical(r):
        raise ValueError("incorrect execution evidence or downstream claim")
    return frozen, r


def prior(parents, parent_pin):
    if len(parents) > 8:
        raise ValueError("managed chain exceeds eight ancestors")
    if bool(parents) != (parent_pin is not None):
        raise ValueError("expected all ancestor paths and the immediate parent pin")
    if parents:
        return audit(parents[0], parent_pin, parents[1:])[0]
    return None


def check_plan(frozen, parents, *, execution=False):
    ManagedPlan.model_validate(frozen)
    before = prior(parents, frozen["parent_pin"])
    wanted = compile_plan(
        frozen["request"],
        before,
        frozen["parent_pin"],
        frozen["base"],
        frozen["budget"],
        execution=execution,
    )
    if canonical(frozen) != canonical(wanted):
        raise ValueError("stale or altered managed plan")
