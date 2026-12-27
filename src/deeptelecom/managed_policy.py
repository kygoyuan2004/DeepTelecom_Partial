"""Deterministic compilation of reviewed requests into complete RF contracts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .agent import admit, contract
from .agent import plan as single_plan
from .base import Strict
from .bundle import hash_file
from .config import JointConfig, OfficialConfig, SceneSpec, SignalConfig, SimulationConfig
from .scenes import asset_record, canonical, digest


class Budget(Strict, frozen=True):
    device: Literal["cpu", "gpu"] = "cpu"
    gpu_memory_mib: int = Field(default=4096, ge=128, le=8192)
    wall_s: float = Field(default=120, gt=0, le=120)
    memory_mib: int = Field(default=2048, ge=128, le=4096)
    output_bytes: int = Field(default=134217728, ge=1, le=134217728)
    max_frames: int = Field(default=256, ge=1, le=256)
    max_rays: int = Field(default=5_000_000, ge=0, le=16_000_000)


Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Base(Strict):
    config: JointConfig
    sha256: Hex


class _SignalBase(Strict):
    config: SignalConfig
    sha256: Hex


class _Signal(Strict):
    kind: Literal["signal"]
    config: SignalConfig
    scene: dict
    preflight: dict


class _CityBase(Strict):
    config: OfficialConfig
    sha256: Hex
    raw_json: str = Field(max_length=750000)


class _City(Strict):
    kind: Literal["official"]
    config: OfficialConfig
    raw_json: str = Field(max_length=750000)
    scene: dict
    preflight: dict


class _Sample(Strict):
    kind: Literal["sample"]
    config: SimulationConfig
    scene: dict
    preflight: dict


class _Joint(Strict):
    kind: Literal["joint"]
    config: JointConfig
    scene: dict
    preflight: dict


class ManagedPlan(Strict):
    """Structural contract. Gateways must also recompile intent and resource policy."""

    schema_id: Literal["managed-plan-v1"]
    profile: Literal["public-cpu", "public-gpu"]
    controller: Literal["bounded-rules-v2"]
    request: str = Field(min_length=1, max_length=512)
    parent_pin: Hex | None
    base: _Base | _CityBase | _SignalBase | None
    jobs: list[Annotated[_Sample | _Joint | _City | _Signal, Field(discriminator="kind")]] = Field(
        min_length=1, max_length=4
    )
    budget: Budget
    source_sha256: Hex
    purpose: Literal["development"]
    requires: Literal["unvalidated"]
    network_actions: list[str] = Field(max_length=0)
    uploads: list[str] = Field(max_length=0)


def _identity():
    folder = Path(__file__).resolve().parent
    return digest(
        canonical({p.relative_to(folder).as_posix(): hash_file(p) for p in folder.rglob("*.py")})
    )


def _compact(text):
    if (
        not isinstance(text, str)
        or not 0 < len(text) <= 512
        or not text.isprintable()
        or re.search(r"(?<=[0-9.])\s+(?=[0-9.])", text)
    ):
        raise ValueError("invalid or ambiguous request")
    return text.lower().strip().rstrip("。！？!?").replace(" ", "").replace("，", ",")


def _modifiers(parts):
    # Keep separators. Removing commas from numbers can change a requested carrier.
    rules = {
        "frequency": r"(?:载频)?([0-9]{1,3}(?:\.[0-9]{1,6})?)ghz",
        "rain": r"雨强([0-9]{1,4}(?:\.[0-9]{1,3})?)mm/h",
        "mode": r"ris(关闭|随机|聚焦|最优|全带功率)",
        "step": r"更新间隔([0-9]{1,3})帧",
        "delay": r"控制延迟([0-9]{1,3})帧",
        "scatter": r"无人机散射(开启|关闭)",
        "seed": r"种子([0-9]{1,10})",
    }
    changes = {}
    for part in parts:
        for key, pattern in rules.items():
            match = re.fullmatch(pattern, part)
            if not match:
                continue
            if key in changes:
                raise ValueError("duplicate intent parameter")
            changes[key] = match[1]
            break
        else:
            raise ValueError("unsupported joint parameter or unit")
    return changes


def _modify(obj, changes, joint):
    c = obj.link if joint else obj
    if not joint and set(changes) - {"frequency", "rain", "seed"}:
        raise ValueError("only frequency, rain and seed changes supported on single runs")
    if "frequency" in changes:
        c.radio.frequency_hz = float(changes["frequency"]) * 1e9
        if joint and obj.motion.carriers_hz is not None:
            if len(obj.motion.carriers_hz) != 1:
                raise ValueError("choose a single-carrier parent")
            obj.motion.carriers_hz = [c.radio.frequency_hz]
    if "rain" in changes:
        weather = c.weather
        if not weather.enabled:
            weather.gas_enabled = weather.fog_enabled = False
            weather.polarization_tilt_deg = 90.0 if c.antenna.polarization == "V" else 0.0
        weather.enabled = weather.rain_enabled = True
        weather.rain_rate_mm_h = float(changes["rain"])
    if "seed" in changes:
        c.seed = int(changes["seed"])
    if "mode" in changes:
        modes = {
            "关闭": "off",
            "随机": "random",
            "聚焦": "focus",
            "最优": "focus",
            "全带功率": "focus",
        }
        if c.ris is None or c.ris.mode not in modes.values():
            raise ValueError("unsupported panel program for managed switching")
        c.ris.mode = modes[changes["mode"]]
        obj.motion.control = {"最优": "optimal", "全带功率": "band_power"}.get(
            changes["mode"], "configured"
        )
    if "step" in changes:
        obj.motion.update_every = int(changes["step"])
    if "delay" in changes:
        obj.motion.latency_frames = int(changes["delay"])
    if "scatter" in changes:
        obj.scatter = changes["scatter"] == "开启"
    return obj


def base_record(config):
    if isinstance(config, OfficialConfig):
        from .official import _request

        q = _request(config)
        return dict(config=q.model_dump(), sha256=digest(q._raw), raw_json=q._raw.decode("utf8"))
    if not isinstance(config, (JointConfig, SignalConfig)):
        raise ValueError("expected a joint, signal or Generate city base")
    return dict(config=config.model_dump(), sha256=digest(canonical(config.model_dump())))


def restore_base(base):
    if "raw_json" in base:
        from .official import _decode

        obj = _decode(base["raw_json"].encode("utf8"))
    elif base["config"].get("schema_id") == "deeptelecom-signal-v1":
        obj = SignalConfig.model_validate(base["config"])
    else:
        obj = JointConfig.model_validate(base["config"])
    if canonical(base_record(obj)) != canonical(base):
        raise ValueError("base does not match independent approval")
    return obj


def _edit_city(obj, changes):
    if set(changes) - {"frequency", "seed"}:
        raise ValueError("registered city supports only frequency and seed changes")
    if "frequency" in changes:
        obj.radio.frequency_ghz = float(changes["frequency"])
    if "seed" in changes:
        obj.seed = int(changes["seed"])
    return obj


def _edit_signal(obj, changes):
    obj.channel = _modify(obj.channel, changes, False)
    return obj


def restore(job):
    if job["kind"] == "signal":
        return SignalConfig.model_validate(job["config"])
    if job["kind"] == "official":
        from .official import _decode

        return _decode(job["raw_json"].encode("utf8"))
    if job["kind"] == "joint":
        return JointConfig.model_validate(job["config"])
    return SimulationConfig.model_validate(job["config"])


def _translate(text, previous, base):
    q = _compact(text)
    following = q.startswith("保持几何条件,") or q in {"60ghz", "改为60ghz"}
    if following:
        if previous is None or base is not None:
            raise ValueError("a verified parent without a new base is required")
        raw = q.partition(",")[2] if q.startswith("保持") else "60ghz"
        edits = [
            re.sub(
                r"^将(载频|雨强|ris|更新间隔|控制延迟|无人机散射|种子)(?:修改为|改为|设为)",
                r"\1",
                p,
            )
            for p in raw.split(",")
        ]
        changes = _modifiers(edits)
        jobs = previous["jobs"]
        if jobs[0]["kind"] == "signal":
            return [(_edit_signal(restore(jobs[0]), changes), "signal")]
        if jobs[0]["kind"] == "official":
            return [(_edit_city(restore(jobs[0]), changes), "official")]
        return [
            (_modify(restore(job), changes, job["kind"] == "joint"), job["kind"]) for job in jobs
        ]
    if previous is not None:
        raise ValueError("parent not consumed by request")
    first, *parts = q.split(",")
    signal_base = base is not None and base["config"].get("schema_id") == "deeptelecom-signal-v1"
    if first in (
        "双基站波形恢复",
        "双站波形恢复",
        "signal",
        "慕尼黑波形恢复",
        "signal_munich",
        "登记波形恢复",
    ):
        from .catalog import preset

        if (first == "登记波形恢复") != signal_base or (base is not None and not signal_base):
            raise ValueError("approved signal base and 登记波形恢复 must be supplied together")
        obj = (
            restore_base(base)
            if signal_base
            else preset(
                "signal_munich" if first in ("慕尼黑波形恢复", "signal_munich") else "signal"
            )
        )
        return [(_edit_signal(obj, _modifiers(parts)), "signal")]
    if signal_base:
        raise ValueError("signal base requires 登记波形恢复")
    if first in ("登记城市仿真", "官网城市仿真", "运行官网城市仿真", "生成官网城市信道"):
        if base is None or "raw_json" not in base:
            raise ValueError("Generate request requires its approved city configuration")
        return [(_edit_city(restore_base(base), _modifiers(parts)), "official")]
    if base is not None and "raw_json" in base:
        raise ValueError("city base requires 官网城市仿真")
    match = re.fullmatch(
        r"(?:运行|生成)?(?:([0-9]+(?:\.[0-9]+)?ghz))?(联合仿真|通信感知联合仿真|联合rt仿真|空地联合仿真|城市联合仿真|协作感知联合仿真|登记场景联合仿真|joint|joint_rt|joint_air|joint_isac|joint_city)",
        first,
    )
    compare = first in {"比较联合仿真的ris策略", "比较联合仿真下的ris策略"}
    if not (match or compare):
        if base is not None:
            raise ValueError("approved base requires 登记场景联合仿真")
        if re.search(r"[0-9][,、][0-9]+(?:\.?[0-9]*)ghz", q):
            raise ValueError("ambiguous carrier")
        return [(c, "sample") for c in single_plan(text)]
    from .joint import joint_preset

    name = match[2] if match else "joint"
    if (name == "登记场景联合仿真") != (base is not None):
        raise ValueError("approved base and registered request must be supplied together")
    config = (
        JointConfig.model_validate(base["config"])
        if base
        else joint_preset(
            {
                "联合rt仿真": "joint_rt",
                "joint_rt": "joint_rt",
                "空地联合仿真": "joint_air",
                "joint_air": "joint_air",
                "协作感知联合仿真": "joint_isac",
                "joint_isac": "joint_isac",
                "城市联合仿真": "joint_city",
                "joint_city": "joint_city",
            }.get(name, "joint")
        )
    )
    if match and match[1]:
        parts.insert(0, match[1])
    changes = _modifiers(parts)
    if compare:
        if "mode" in changes:
            raise ValueError("a comparison already specifies the RIS modes")
        return [
            (_modify(config.model_copy(deep=True), dict(changes, mode=mode), True), "joint")
            for mode in ("关闭", "随机", "聚焦", "最优")
        ]
    return [(_modify(config, changes, True), "joint")]


def _job(obj, kind, *, device, execution=False):
    from .api import preflight

    if kind == "official":
        from .official import _request

        obj = _request(obj)
        checked = preflight(obj, device=device, execution=execution)
        if obj.cpu_threads > 4:
            raise ValueError("managed city runs support at most four CPU threads")
        cost = dict(
            **checked,
            frames=checked["positions"],
            rays=checked["path_rays"] + checked["coverage_rays"],
        )
        return dict(
            kind=kind,
            config=obj.model_dump(),
            raw_json=obj._raw.decode("utf8"),
            scene=asset_record(SceneSpec(id=obj.scene.name)),
            preflight=cost,
        )
    if kind == "signal":
        obj = SignalConfig.model_validate(obj.model_dump())
        c = obj.channel
        rt = c.solver
        if not rt.deterministic:
            raise ValueError("managed signal runs require deterministic Sionna candidates")
    elif kind == "joint":
        obj = JointConfig.model_validate(obj.model_dump())
        c = obj.link
        rt = obj.rt
    else:
        c = obj = SimulationConfig.model_validate(obj.model_dump())
        rt = c.solver if c.solver.backend == "sionna" else None
    if c.scene.id == "local":
        raise ValueError("managed profile forbids local paths")
    if device == "gpu" and rt is None:
        raise ValueError("GPU requires a supported Sionna RT task")
    if rt is not None:
        if rt.device == "gpu" and device != "gpu":
            raise ValueError("GPU config cannot run with CPU profile")
        rt.device = device
    if kind == "sample":
        admit(contract(c))
    cost = preflight(obj, execution=execution)
    return dict(kind=kind, config=obj.model_dump(), scene=asset_record(c.scene), preflight=cost)


def compile_plan(text, previous=None, parent_pin=None, base=None, budget=None, *, execution=False):
    if base is not None:
        if not isinstance(base, dict) or not {"config", "sha256"} <= base.keys():
            raise ValueError("invalid base approval")
        restore_base(base)
    budget = Budget.model_validate({} if budget is None else budget)
    if budget.device == "cpu" and budget.gpu_memory_mib != 4096:
        raise ValueError("GPU budget requires GPU device")
    jobs = [
        _job(obj, kind, device=budget.device, execution=execution)
        for obj, kind in _translate(text, previous, base)
    ]
    if budget.max_rays > 5_000_000 and (
        len(jobs) != 1
        or jobs[0]["kind"] != "official"
        or not jobs[0]["preflight"]["coverage_rays"]
        or jobs[0]["preflight"]["path_rays"] > 5_000_000
    ):
        raise ValueError("extra ray budget is only for one approved city map")
    if not 1 <= len(jobs) <= 4:
        raise ValueError("expected one to four approved jobs")
    if len({canonical(j["config"]) for j in jobs}) != len(jobs):
        raise ValueError("change would collapse distinct comparison arms")
    costs = [j["preflight"] for j in jobs]
    frames = sum(c.get("frames", 1) * c.get("carriers", 1) for c in costs)
    rays = sum(c["rays"] for c in costs)
    projected = sum(c.get("estimated_bytes", 0) for c in costs)
    if frames > budget.max_frames or rays > budget.max_rays or projected > budget.output_bytes:
        raise ValueError("aggregate simulation budget exceeded")
    result = ManagedPlan(
        schema_id="managed-plan-v1",
        profile="public-" + budget.device,
        controller="bounded-rules-v2",
        request=text,
        parent_pin=parent_pin,
        base=base,
        jobs=jobs,
        budget=budget.model_dump(),
        source_sha256=_identity(),
        purpose="development",
        requires="unvalidated",
        network_actions=[],
        uploads=[],
    ).model_dump()
    if len(canonical(result)) >= 2_000_000:
        raise ValueError("managed plan exceeds 2 MB")
    return result
