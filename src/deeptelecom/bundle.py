"""Atomic bundles, integrity, internal physics, and verified reuse."""

import csv
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np

from .channels import ChannelData, SionnaBackend, response
from .config import SimulationConfig, parse, unique, validate
from .reports import figure, heatmap, physics, preview
from .ris import RISBackend
from .scenes import asset_record, canonical, digest
from .uav import simulate

RunManifest = dict[str, object]
ValidationReport = dict[str, object]
RAW = (
    "a_raw",
    "valid",
    "tau_s",
    "lengths_m",
    "elevations_deg",
    "interactions",
    "objects",
    "vertices",
    "theta_t",
    "theta_r",
    "phi_t",
    "phi_r",
    "doppler",
)


def hash_file(f):
    import hashlib

    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    path.write_bytes(canonical(obj) + b"\n")


def read(path):
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)


def command(argv):
    try:
        return subprocess.run(
            argv,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def runtime(c):
    package = Path(__file__).resolve().parent
    source = {
        f.relative_to(package).as_posix(): hash_file(f) for f in sorted(package.rglob("*.py"))
    }
    root = package.parent
    git = ["git", "-C", str(root)]
    commit = command(git + ["rev-parse", "HEAD"]) if (root / ".git").is_dir() else None
    dirty = command(git + ["status", "--porcelain", "--", "deeptelecom"]) if commit else None
    deps = {"python": platform.python_version()}
    for name in (
        "deeptelecom",
        "sionna-rt",
        "mitsuba",
        "drjit",
        "numpy",
        "scipy",
        "pydantic",
        "pyyaml",
    ):
        try:
            deps[name] = version(name)
        except PackageNotFoundError:
            deps[name] = None
    gpu = c.solver.device == "gpu"
    hardware = (
        command(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
        if gpu
        else platform.processor()
    )
    return dict(
        commit=commit,
        dirty=bool(dirty) if dirty is not None else None,
        source_sha256=digest(canonical(source)),
        dependencies=deps,
        container=os.getenv(
            "DEEPTELECOM_IMAGE", "unidentified" if Path("/.dockerenv").exists() else None
        ),
        hardware=hardware or platform.machine(),
        os=platform.system(),
        device="cuda" if gpu else "cpu",
        visible_devices=os.getenv("CUDA_VISIBLE_DEVICES") if gpu else None,
    )


def ray_key(c, scene, env):
    params = c.model_dump(exclude={"weather", "outputs"})
    return digest(canonical([params, scene, env]))


def describe(c, d):
    if c.uav:
        return {}
    if c.ris:
        from .ris import describe as describe_ris

        return describe_ris(c, d)
    return dict(
        model="Sionna RT 2.2.1 synthetic array",
        axes={
            "cir": ["rx", "rx_port", "tx", "tx_port", "path"],
            "tau_s": ["rx", "tx", "path"],
            "cfr": ["rx", "rx_port", "tx", "tx_port", "offset"],
            "vertices": ["depth", "rx", "tx", "path", "xyz"],
        },
        angles="theta from +z, phi from +x toward +y, radians, t departure / r arrival",
        doppler="Hz, positive approaching",
        power="incoherent sum averaged over port pairs. coherent_gain per offset and port pair",
        phase="carrier included, CFR uses offsets only",
        invalid="Use valid mask. Zero fields and -inf dB when undetected. Missing keys are not computed.",
        precision="RT float32, derived complex128",
    )


@dataclass
class DatasetBundle:
    config: SimulationConfig
    data: ChannelData
    metadata: dict
    manifest: RunManifest


@dataclass
class SimulationResult(DatasetBundle):
    def export(self, out):
        path = Path(out)
        if path.exists():
            raise FileExistsError(path)
        tmp = path.with_name("." + path.name + "." + self.manifest["run_id"] + ".partial")
        tmp.mkdir(parents=True, exist_ok=False)
        for sub in ("data", "logs", "figures"):
            (tmp / sub).mkdir()
        c = self.config
        fmt = c._format
        raw = c._original
        if raw is not None and parse(raw, fmt).model_dump() != c.model_dump():
            original = "original." + fmt
            (tmp / original).write_bytes(raw)
            self.manifest["original_input"] = {
                "filename": original,
                "sha256": digest(raw),
                "resolved_changes": [
                    k for k, v in parse(raw, fmt).model_dump().items() if v != c.model_dump()[k]
                ],
            }
        if raw is None or parse(raw, fmt).model_dump() != c.model_dump():
            fmt = "json"
            raw = canonical(c.model_dump())
        (tmp / ("config." + fmt)).write_bytes(raw)
        write(tmp / "resolved_config.json", c.model_dump())
        write(tmp / "metadata.json", self.metadata)
        np.savez_compressed(tmp / "data/sample.npz", **self.data)
        write(
            tmp / "validation.json",
            physics(c, self.data, object_map=self.metadata.get("object_map")),
        )
        prev = self.metadata["preview"]
        write(
            tmp / "logs/events.json",
            dict(
                phase="solved",
                run_id=self.manifest["run_id"],
                elapsed_s=self.manifest["elapsed_s"],
                parent=self.manifest["parent"],
            ),
        )
        with (tmp / "data/summary.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["field", "value"])
            writer.writerows(prev["summary"].items())
        for i, ch in enumerate(prev["charts"]):
            (tmp / f"figures/{i}.svg").write_text(figure(ch), encoding="utf8")
        if c.uav:
            (tmp / "figures/stft.png").write_bytes(heatmap(self.data))
        (tmp / "report.md").write_text(
            "# "
            + prev["title"]
            + "\n\nSimulation · external validation unavailable\n\n"
            + "\n".join(f"- {k} = {v}" for k, v in prev["summary"].items())
            + "\n\n![First series](figures/0.svg)\n"
            + ("![STFT station 0](figures/stft.png)\n" if c.uav else ""),
            encoding="utf8",
        )
        outputs = inventory(tmp)
        self.manifest.update(input_sha256=digest(raw), input_file="config." + fmt, outputs=outputs)
        write(tmp / "run_manifest.json", self.manifest)
        (tmp / "checksums.sha256").write_bytes(checksums(tmp, outputs))
        verify(tmp)
        if path.exists():
            raise FileExistsError(path)
        tmp.rename(path)
        return path


def inventory(path):
    entries = {}
    for f in path.rglob("*"):
        if f.is_symlink():
            raise ValueError("symlink in bundle")
        key = f.relative_to(path).as_posix()
        if f.is_file() and key not in {"run_manifest.json", "checksums.sha256"}:
            entries[key] = {"size": f.stat().st_size, "sha256": hash_file(f)}
    return entries


def checksums(path, entries):
    return "".join(
        v["sha256"] + "  " + k + "\n"
        for k, v in sorted(
            {
                **entries,
                "run_manifest.json": {"sha256": hash_file(path / "run_manifest.json")},
            }.items()
        )
    ).encode()


def generate(
    config: SimulationConfig, *, parent=None, local_scene=None, ray_source=None
) -> SimulationResult:
    start = time.perf_counter()
    c = config.model_copy(deep=True)
    validate(c, local_scene=local_scene, execution=True)
    scene = asset_record(c.scene, local_scene)
    env = runtime(c)
    b = c.solver.backend
    key = ray_key(c, scene, env)
    parent_id = cache = None
    prior = None
    if parent:
        prior = load(parent)
        parent_id = {
            "run_id": prior.manifest["run_id"],
            "manifest_sha256": hash_file(Path(parent) / "run_manifest.json"),
        }
    if ray_source:
        prior = load(ray_source)
    if b == "sionna":
        trace = {}
        if prior and prior.manifest["ray_key"] == key:
            raw = {k: prior.data[k] for k in RAW}
            trace = {
                k: prior.metadata[k]
                for k in ("material_reference", "object_map")
                if k in prior.metadata
            }
            cache = {
                "run_id": prior.manifest["run_id"],
                "manifest_sha256": hash_file(Path(ray_source or parent) / "run_manifest.json"),
            }
        else:
            raw = SionnaBackend().solve(c, local_scene, trace=trace)
        d = {**raw, **response(c, raw)}
        meta = describe(c, d)
        meta.update(trace)
        _check_trace(c, meta, d)
    elif b == "ris":
        d = RISBackend().solve(c)
        meta = describe(c, d)
    else:
        d, meta = simulate(c)
    d.update(
        tx_m=np.array([n.position_m for n in c.transmitters]),
        rx_m=np.array([n.position_m for n in c.receivers]).reshape(-1, 3),
        frequency_hz=np.array(c.radio.frequency_hz),
    )
    if "time_s" not in d:
        d["time_s"] = np.array([0.0])
    physics(c, d, object_map=meta.get("object_map"))
    meta.update(
        schema_id="deeptelecom-sample-v1",
        source="simulation",
        resolved_config=c.model_dump(),
        preview=preview(c, d),
        tensors={k: dict(dtype=str(v.dtype), shape=list(v.shape)) for k, v in d.items()},
    )
    manifest = dict(
        schema_id="deeptelecom-run-v1",
        run_id=uuid4().hex,
        created_utc=datetime.now(UTC).isoformat(),
        resolved_sha256=digest(canonical(c.model_dump())),
        scene=scene,
        environment=env,
        solver=c.solver.model_dump(),
        solver_version=env["dependencies"]["sionna-rt" if b == "sionna" else "deeptelecom"],
        seed=c.seed,
        weather=c.weather.model_dump(),
        propagation=c.propagation.model_dump(),
        physical_validation="unvalidated",
        uses=["simulation"],
        parent=parent_id,
        cache=cache,
        ray_key=key,
        elapsed_s=time.perf_counter() - start,
        tolerance=dict(rtol=2e-6, atol=1e-14),
    )
    return SimulationResult(c, d, meta, manifest)


def _check_trace(c, meta, d):
    from .config import CITIES
    from .rt_materials import check_objects, check_reference

    if "object_map" in meta or "material_reference" in meta:
        if c.scene.id not in CITIES:
            raise ValueError("unexpected RT material information")
        check_reference(c.scene.id, c.radio.frequency_hz, meta.get("material_reference"))
        check_objects(c.scene.id, meta.get("object_map"), d)


def _verify(path):
    path = Path(path)
    files = inventory(path)
    m = read(path / "run_manifest.json")
    if files != m["outputs"] or checksums(path, files) != (path / "checksums.sha256").read_bytes():
        raise ValueError("bundle checksum mismatch")
    if "original_input" in m:
        src = m["original_input"]
        if (
            src["filename"] not in {"original.yaml", "original.json"}
            or hash_file(path / src["filename"]) != src["sha256"]
        ):
            raise ValueError("original input mismatch")
    if m["input_file"] not in ("config.json", "config.yaml"):
        raise ValueError("invalid input filename")
    raw = (path / m["input_file"]).read_bytes()
    c = parse(raw, m["input_file"].split(".")[1])
    saved = read(path / "resolved_config.json")
    # The first public contract lacked later optional fields. Authenticate the stored
    # representation before expanding it, and reject non-default values hidden there.
    legacy = m["environment"]["dependencies"]["deeptelecom"] == "0.1.0"
    if (
        digest(raw) != m["input_sha256"]
        or digest(canonical(saved)) != m["resolved_sha256"]
        or (not legacy and saved != c.model_dump())
        or SimulationConfig.model_validate(saved).model_dump() != c.model_dump()
    ):
        raise ValueError("configuration mismatch")
    raw_key = digest(
        canonical(
            [
                {k: v for k, v in saved.items() if k not in ("weather", "outputs")},
                m["scene"],
                m["environment"],
            ]
        )
    )
    if m["scene"].get("id") != c.scene.id or m["scene"].get("version") != c.scene.version:
        raise ValueError("scene reference mismatch")
    if c.scene.id != "local":
        validate(c)
        if (
            c.scene.id in ("room", "blocked", "reflector", "outdoor")
            and asset_record(c.scene) != m["scene"]
        ):
            raise ValueError("changed scene")
    elif c.scene.asset_sha256 != m["scene"]["sha256"]:
        raise ValueError("changed local scene")
    for k in ["seed", "solver", "weather", "propagation"]:
        if m[k] != c.model_dump()[k]:
            raise ValueError(f"manifest {k} mismatch")
    if (
        m["physical_validation"] != "unvalidated"
        or m["uses"] != ["simulation"]
        or raw_key != m["ray_key"]
    ):
        raise ValueError("unsupported claim or stale source identity")
    meta = read(path / "metadata.json")
    with np.load(path / "data/sample.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if (
        meta["source"] != "simulation"
        or meta["resolved_config"] != saved
        or meta["preview"] != preview(c, d)
        or meta["tensors"]
        != {k: dict(dtype=str(v.dtype), shape=list(v.shape)) for k, v in d.items()}
    ):
        raise ValueError("sample metadata mismatch")
    _check_trace(c, meta, d)
    report = physics(c, d, object_map=meta.get("object_map"))
    if report != read(path / "validation.json"):
        raise ValueError("false validation")
    return DatasetBundle(c, d, meta, m), dict(integrity="PASS", run_id=m["run_id"], **report)


def verify(path) -> ValidationReport:
    return _verify(path)[1]


def load(path) -> DatasetBundle:
    return _verify(path)[0]


def replay(path, out, *, local_scene=None):
    old = load(path)
    fresh = generate(old.config, local_scene=local_scene)
    fresh.export(out)
    if fresh.manifest["scene"] != old.manifest["scene"]:
        raise ValueError("scene drift")
    exact = True
    historical = old.manifest["environment"]["dependencies"]["deeptelecom"] == "0.1.0"
    if old.data.keys() != fresh.data.keys() and not (
        historical and old.data.keys() < fresh.data.keys()
    ):
        raise ValueError("tensor inventory drift")
    for name, x in old.data.items():
        y = fresh.data[name]
        if y.dtype != x.dtype or y.shape != x.shape:
            raise ValueError("tensor schema drift")
        exact &= x.tobytes() == y.tobytes()
        if x.dtype.kind in "biu":
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, rtol=2e-6, atol=1e-14, err_msg=name)
    return {
        "tensor_bytes_equal": exact,
        "added_tensors": sorted(fresh.data.keys() - old.data.keys()),
        "within_tolerance": True,
        "statistical": "NOT_RUN",
        "run_id": fresh.manifest["run_id"],
    }
