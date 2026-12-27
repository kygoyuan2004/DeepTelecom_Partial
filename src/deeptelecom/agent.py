"""Bounded natural language plans and an evidence gateway. No code generation."""

import re
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from .base import Strict
from .bundle import generate, hash_file, load, read, verify, write
from .catalog import preset
from .config import SimulationConfig, capabilities, validate
from .scenes import asset_record, canonical, digest


class Contract(Strict):
    schema_id: Literal["rf-sim/1"] = "rf-sim/1"
    profile: Literal["public", "zijingang"] = "public"
    config: SimulationConfig
    geometry: str
    materials: str
    purpose: Literal["development", "operational"] = "development"
    requires: Literal["unvalidated", "calibrated", "externally_validated"] = "unvalidated"
    network: Literal["deny"] = "deny"
    upload: Literal["none"] = "none"
    wall_s: int = Field(default=120, gt=0)
    memory_mib: int = Field(default=2048, gt=0)
    output_bytes: int = Field(default=134217728, gt=0)
    references: dict[str, str] = {}


def contract(c, local=None, profile="public"):
    validate(c, local_scene=local)
    record = asset_record(c.scene, local)
    return Contract(
        config=c, geometry=record["geometry"], materials=record["materials"], profile=profile
    )


def admit(order: Contract, *, local=None, registered=None):
    order = Contract.model_validate(order.model_dump())
    c = order.config
    validate(c, local_scene=local)
    if order.wall_s > 120 or order.memory_mib > 2048 or order.output_bytes > 134217728:
        raise ValueError("budget exceeded")
    if order.purpose != "development" or order.requires != "unvalidated":
        raise ValueError("no calibration or operational authority")
    if any(not v or v != (registered or {}).get(k) for k, v in order.references.items()):
        raise ValueError("untrusted or missing reference")
    a = asset_record(c.scene, local)
    if (order.geometry, order.materials) != (a["geometry"], a["materials"]):
        raise ValueError("stale asset")
    if order.profile == "zijingang":
        from .managed_profiles import check_campus

        check_campus(c, local, scene_digest=CAMPUS, receiver_digest=CAMPUS_RX)
    elif local is not None:
        raise ValueError("public profile forbids local assets")
    return digest(canonical(order.model_dump()))


CAMPUS_RX = "746968245cb5e407cd0fa919ff353832ae4cd2c3a18ccc50805e221827b17dd0"
CAMPUS = "431a02ddedd27760a9f3e8e24b9219dc273ad04d89482653180c57a5bcc87398"


def plan(text: str, previous=None):
    """Small, explicit grammar. Do not infer unspecified numerical parameters."""
    if (
        not isinstance(text, str)
        or not 0 < len(text) <= 512
        or re.search(r"[0-9.][ ，、。,！!？?]+[0-9.]|[0-9]\.\.", text)
    ):
        raise ValueError("invalid request or ambiguous numeric token")
    q = re.sub(r"[ ，、。,！!？?]+|\.(?!\d)", "", text.lower()).strip()
    if previous and q not in ("保持几何条件将载频修改为60ghz", "60ghz", "改为60ghz"):
        raise ValueError("parent not consumed by request")
    if q in ("生成3.5ghz室内信道", "3.5ghzindoor", "indoor"):
        return [preset("indoor")]
    if q in ("比较28ghz下晴天25mm/h和50mm/h降雨", "28ghzrain", "比较28ghz晴天25mm/h和50mm/h降雨"):
        series = []
        for rate in (0, 25, 50):
            c = preset("outdoor")
            c.weather.rain_rate_mm_h = float(rate)
            series.append(c)
        return series
    if q in ("保持几何条件将载频修改为60ghz", "60ghz", "改为60ghz"):
        if not previous:
            raise ValueError("need a verified parent")
        series = []
        for p in previous:
            receipt = read(Path(p).with_suffix(".receipt.json"))
            check_use(p, receipt, "power")
            c = load(p).config
            c.radio.frequency_hz = 60e9
            series.append(c)
        return series
    if q in ("生成室外四旋翼uav轨迹回波和stft", "outdooruav", "uav"):
        return [preset("uav")]
    if q in ("比较ris开关随机相位和聚焦相位", "ris"):
        series = []
        for mode in ("off", "random", "focus"):
            c = preset("ris")
            c.ris.mode = mode
            series.append(c)
        return series
    raise ValueError(
        "unsupported request, supported templates: indoor, 28GHz rain, 60GHz follow-up, UAV, RIS, use"
    )


def check_use(path, receipt, purpose):
    if hash_file(Path(path) / "run_manifest.json") != receipt["manifest_sha256"]:
        raise ValueError("untrusted manifest")
    data = load(path)
    if (
        data.manifest["run_id"] != receipt["run_id"]
        or data.manifest["resolved_sha256"] != receipt["resolved_sha256"]
    ):
        raise ValueError("receipt mismatch")
    expected = dict(
        run_id=data.manifest["run_id"],
        manifest_sha256=hash_file(Path(path) / "run_manifest.json"),
        resolved_sha256=data.manifest["resolved_sha256"],
        order=admit(contract(data.config)),
        integrity="PASS",
        execution="policy passed",
        provenance="simulation",
        validation="unvalidated",
        summary=data.metadata["preview"]["summary"],
        reuse=bool(data.manifest["cache"]),
    )
    if canonical(receipt) != canonical(expected):
        raise ValueError("inconsistent receipt claims")
    from .managed_modalities import available_uses, decide

    allowed, reason = decide(purpose, [available_uses(data.data, data.config)])
    return {
        "purpose": purpose,
        "allowed": allowed,
        "reason": reason,
        "physical_validation": "unvalidated",
        "integrity": "PASS",
        "provenance": "matched supplied receipt",
        "execution": "local simulation",
        "run_id": receipt["run_id"],
    }


def resources(order, wall, memory_mib, size):
    if not all(
        (type(v) is int or (isinstance(v, float) and np.isfinite(v))) and v >= 0
        for v in (wall, memory_mib, size)
    ):
        raise ValueError("invalid resource measurement")
    if wall > order.wall_s:
        raise ValueError("wall exceeded")
    if memory_mib > order.memory_mib:
        raise ValueError("memory exceeded")
    if size > order.output_bytes:
        raise ValueError("output exceeded")


def execute(text, out, *, previous=None, proposed=None):
    if text.startswith(("用途 ", "use ")):
        if proposed is not None:
            raise ValueError("use checks do not accept simulation proposals")
        if not previous:
            raise ValueError("registered result required")
        return [
            check_use(p, read(Path(p).with_suffix(".receipt.json")), text.split(" ", 1)[1])
            for p in previous
        ]
    expected = plan(text, previous)
    if proposed is not None and [c.model_dump() for c in proposed] != [
        c.model_dump() for c in expected
    ]:
        raise ValueError("intent/config mismatch")
    orders = [contract(c) for c in expected]
    ids = [admit(o) for o in orders]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "plan.json",
        dict(
            text=text,
            controller="rule-v1",
            capabilities=capabilities(),
            orders=[o.model_dump() for o in orders],
        ),
    )
    results = []
    for i, (o, ident) in enumerate(zip(orders, ids, strict=False)):
        start = time.perf_counter()
        parent = previous[i] if previous else (out / "00" if i else None)
        run = generate(o.config, parent=parent, ray_source=out / "00" if i and previous else None)
        size = sum(a.nbytes for a in run.data.values())
        resources(o, time.perf_counter() - start, size / 2**20, size)
        path = run.export(out / f"{i:02}")
        report = verify(path)
        resources(
            o,
            time.perf_counter() - start,
            size / 2**20,
            sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
        )
        receipt = dict(
            order=ident,
            run_id=report["run_id"],
            manifest_sha256=hash_file(path / "run_manifest.json"),
            resolved_sha256=run.manifest["resolved_sha256"],
            integrity=report["integrity"],
            execution="policy passed",
            provenance="simulation",
            validation="unvalidated",
            summary=run.metadata["preview"]["summary"],
            reuse=bool(run.manifest["cache"]),
        )
        write(path.with_suffix(".receipt.json"), receipt)
        results.append(receipt)
    return results
