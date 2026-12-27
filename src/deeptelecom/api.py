"""One public dispatcher across typed requests. Individual backends retain their own semantics."""

import json
from pathlib import Path
from typing import Literal, TypeAlias

import yaml

from . import bundle, joint, official, radar, signals
from .config import (
    JointConfig,
    Loader,
    OfficialConfig,
    RadarConfig,
    SignalConfig,
    SimulationConfig,
    parse,
    unique,
)
from .scenes import LocalScene

Request: TypeAlias = SimulationConfig | JointConfig | OfficialConfig | RadarConfig | SignalConfig
Device: TypeAlias = Literal["cpu", "gpu"]


def load_request(source: str | Path) -> Request:
    """Load a simulator YAML/JSON or a city export. Never execute bundled programs."""
    path = Path(source)
    if path.is_dir() or path.suffix.lower() == ".zip":
        return official.load_official(path)
    with path.open("rb") as src:
        raw = src.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("request too large")
    text = raw.decode("utf-8-sig")
    as_json = path.suffix.lower() == ".json"
    obj = json.loads(text, object_pairs_hook=unique) if as_json else yaml.load(text, Loader=Loader)
    if not isinstance(obj, dict):
        raise ValueError("expected a configuration object")
    if obj.get("schema_id") == "deeptelecom-signal-v1":
        return signals.parse_signal(raw, is_json=as_json)
    if obj.get("schema_id") == "deeptelecom-radar-v1":
        return radar.parse_radar(raw, is_json=as_json)
    if obj.get("schema_id") == "deeptelecom-joint-v1" or ("link" in obj and "motion" in obj):
        return joint.parse_joint(raw, is_json=as_json)
    if as_json and ("base_stations" in obj or "base_station" in obj):
        return official._decode(raw)
    return parse(raw, "json" if as_json else "yaml")


def _typed(request: Request | str | Path, device: Device | None, local_scene):
    if device is not None and device not in ("cpu", "gpu"):
        raise ValueError("invalid device")
    obj = (
        load_request(request) if isinstance(request, (str, Path)) else request.model_copy(deep=True)
    )
    if not isinstance(obj, (SimulationConfig, SignalConfig)) and local_scene is not None:
        raise ValueError("only config-v1 and signal-v1 accept --local-scene")
    if device is not None:
        if isinstance(obj, SignalConfig):
            obj.channel.solver.device = device
        if isinstance(obj, SimulationConfig):
            obj.solver.device = device
        if isinstance(obj, (JointConfig, RadarConfig)):
            if obj.rt is None:
                raise ValueError("a device override needs a joint RT solver")
            obj.rt.device = device
    return obj


def preflight(
    request: Request | str | Path,
    *,
    device: Device | None = None,
    local_scene: LocalScene | None = None,
    execution: bool = False,
) -> dict:
    from .config import validate

    c = _typed(request, device, local_scene)
    if isinstance(c, SignalConfig):
        return signals.validate_signal(c, local_scene=local_scene, execution=execution)
    if isinstance(c, RadarConfig):
        return radar.validate_radar(c, execution=execution)
    if isinstance(c, JointConfig):
        return joint.validate_joint(c, execution=execution)
    if isinstance(c, OfficialConfig):
        return official.validate_official(c, device=device or "cpu", execution=execution)
    return validate(c, local_scene=local_scene, execution=execution)


def run(
    request: Request | str | Path,
    out: str | Path,
    *,
    device: Device | None = None,
    local_scene: LocalScene | None = None,
    parent: str | Path | None = None,
    ray_source: str | Path | None = None,
    resume: bool = False,
) -> dict:
    """Generate an immutable run folder. Return the backend's receipt."""
    c = _typed(request, device, local_scene)
    if (parent is not None or ray_source is not None) and not isinstance(c, SimulationConfig):
        raise ValueError("ray parent is supported only for config-v1")
    if isinstance(c, RadarConfig):
        return radar.generate_radar(c, out, resume=resume)
    if resume and not isinstance(c, JointConfig):
        raise ValueError("resume requires a joint run or the dedicated batch/corpus commands")
    if isinstance(c, SignalConfig):
        return signals.generate_signal(c, out, local_scene=local_scene)
    if isinstance(c, JointConfig):
        return joint.generate_joint(c, out, resume=resume)
    if isinstance(c, OfficialConfig):
        return official.generate_official(c, out, device=device or "cpu")
    if Path(out).exists():
        raise FileExistsError(out)
    result = bundle.generate(c, parent=parent, ray_source=ray_source, local_scene=local_scene)
    result.export(out)
    return dict(
        run_id=result.manifest["run_id"],
        out=str(out),
        summary=result.metadata["preview"]["summary"],
    )


def _kind(path):
    folder = Path(path)
    if (folder / "signal.json").is_file():
        return "signal"
    if (folder / "radar.json").is_file():
        return "radar"
    if (folder / "joint.json").is_file():
        return "joint"
    if (folder / "channels.npz").is_file() and (folder / "paths.npz").is_file():
        return "official"
    return "bundle"


def verify_run(path: str | Path, *, expected_sha256: str | None = None) -> dict:
    """Pin joint.json, city metadata.json, or the standalone run_manifest.json."""
    kind = _kind(path)
    if kind == "joint":
        return joint.verify_joint(path, expected_sha256=expected_sha256)
    if kind == "signal":
        return signals.verify_signal(path, expected_sha256=expected_sha256)
    if kind == "radar":
        return radar.verify_radar(path, expected_sha256=expected_sha256)
    if kind == "official":
        return official.verify_official(path, expected_sha256=expected_sha256)
    if (
        expected_sha256 is not None
        and bundle.hash_file(Path(path) / "run_manifest.json") != expected_sha256
    ):
        raise ValueError("unexpected bundle digest")
    return bundle.verify(path)


def load_data(path: str | Path, *, expected_sha256: str | None = None):
    """Return verified native arrays. Official city arrays are grouped by NPZ filename."""
    kind = _kind(path)
    if kind == "joint":
        return joint.load_joint_data(path, expected_sha256=expected_sha256)
    if kind == "signal":
        return signals.load_signal_data(path, expected_sha256=expected_sha256)
    if kind == "radar":
        return radar.load_radar_data(path, expected_sha256=expected_sha256)
    if kind == "official":
        return official.load_official_data(path, expected_sha256=expected_sha256)
    if (
        expected_sha256 is not None
        and bundle.hash_file(Path(path) / "run_manifest.json") != expected_sha256
    ):
        raise ValueError("unexpected bundle digest")
    return bundle.load(path).data


def replay_run(path: str | Path, out: str | Path, *, local_scene: LocalScene | None = None) -> dict:
    kind = _kind(path)
    if kind == "bundle":
        return bundle.replay(path, out, local_scene=local_scene)
    if kind == "signal":
        return signals.replay_signal(path, out, local_scene=local_scene)
    if local_scene is not None:
        raise ValueError("unexpected local scene")
    if kind == "joint":
        return joint.replay_joint(path, out)
    if kind == "radar":
        return radar.replay_radar(path, out)
    official.verify_official(path)
    device = bundle.read(Path(path) / "metadata.json")["preflight"]["device"]
    return official.generate_official(official.load_official(path), out, device=device)


def compare_runs(reference, candidate, *, expected_sha256=None, candidate_sha256=None):
    """Compare two verified run directories under the matching backend's numerical policy."""
    from .comparison import compare_runs as compare

    return compare(
        reference, candidate, expected_sha256=expected_sha256, candidate_sha256=candidate_sha256
    )
