"""Paired flight corpora with native point/joint artifacts and group-safe splits."""

from __future__ import annotations

import csv
import io
import json
import platform
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .base import Strict
from .bundle import generate, hash_file, load, read, write
from .catalog import preset
from .config import SimulationConfig, WeatherConfig, validate
from .scenes import canonical, digest
from .uav import sample_trajectory

PARTS = ("train", "validation", "test")
DEFAULT_COUNTS = (12, 6, 6)
DEFAULT_SEED = 41271
PLAN_LIMIT = 16_000_000


class Flight(Strict):
    source: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    split: Literal["train", "validation", "test"]
    request: dict


class CorpusPlan(Strict):
    """Each request is the first condition, all variations inherit its split and motion."""

    schema_id: Literal["deeptelecom-corpus-v1"] = "deeptelecom-corpus-v1"
    backend: Literal["point", "joint"]
    seed: int = Field(ge=0, le=2**31 - 1)
    carriers_hz: list[float] = Field(min_length=1, max_length=8)
    weather: list[WeatherConfig] = Field(min_length=1, max_length=8)
    flights: list[Flight] = Field(min_length=3, max_length=256)

    @model_validator(mode="after")
    def validate_design(self):
        if set(s.split for s in self.flights) != set(PARTS):
            raise ValueError("need train, validation and test flights")
        if len({s.source for s in self.flights}) != len(self.flights):
            raise ValueError("duplicate source ID")
        if len(set(self.carriers_hz)) != len(self.carriers_hz):
            raise ValueError("duplicate carrier")
        if len({canonical(w.model_dump()) for w in self.weather}) != len(self.weather):
            raise ValueError("duplicate weather condition")
        if len(self.flights) * len(self.carriers_hz) * len(self.weather) > 512:
            raise ValueError("at most 512 flight-carrier-weather combinations")
        return self

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected a regular corpus plan file")
        if path.stat().st_size > PLAN_LIMIT:
            raise ValueError("corpus plan exceeds 16 MB")
        return cls.model_validate(read(path))

    def save(self, path):
        self.jobs()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config = self.model_dump()
        pretty = (json.dumps(config, indent=2, allow_nan=False) + "\n").encode()
        with path.open("xb") as f:
            f.write(pretty if len(pretty) <= PLAN_LIMIT else canonical(config) + b"\n")

    def jobs(self, *, execution=False):
        """Resolve all planned jobs before starting the first expensive solve."""
        checked = type(self).model_validate(self.model_dump())
        if len(canonical(checked.model_dump())) >= PLAN_LIMIT:
            raise ValueError("corpus plan exceeds 16 MB")
        return list(_resolve(checked, execution))


def make_plan(
    backend="point",
    *,
    counts=DEFAULT_COUNTS,
    seed=DEFAULT_SEED,
    carriers_hz=None,
    rain_mm_h=(0.0, 25.0),
):
    """Generate independent station/aircraft layouts. Every axis is explicit in the saved plan."""
    if (
        len(counts) != 3
        or any(type(n) is not int or n < 1 for n in counts)
        or sum(counts) > 256
        or type(seed) is not int
        or not 0 <= seed < 2**31
    ):
        raise ValueError("invalid split counts or seed")
    if backend == "joint":
        from .joint import joint_preset

        base = joint_preset("joint")
    elif backend == "point":
        base = preset("uav")
    else:
        raise ValueError("unsupported corpus backend")
    carriers = list(carriers_hz) if carriers_hz is not None else [3.5e9, 28e9]
    climates = [
        WeatherConfig(
            enabled=True, rain_rate_mm_h=r, polarization_tilt_deg=90.0, elevation_mode="auto"
        )
        for r in rain_mm_h
    ]
    if not carriers or not climates:
        raise ValueError("empty frequency or weather grid")
    splits = np.repeat(PARTS, counts)
    np.random.default_rng([seed, 0]).shuffle(splits)
    flights = []
    for i, split in enumerate(splits):
        rng = np.random.default_rng([seed, i + 1])
        request = base.model_copy(deep=True)
        link = request if backend == "point" else request.link
        if backend == "joint":
            request.motion.carriers_hz = carriers
        link.seed = int(rng.integers(0, 2**31))
        link.radio.frequency_hz = float(carriers[0])
        link.weather = climates[0].model_copy(deep=True)
        for node in link.transmitters:
            node.position_m = (np.asarray(node.position_m) + rng.uniform(-3.0, 3.0, 3)).tolist()
        uav = request.uav
        origin = np.array([80.0, 0.0, 50.0]) + rng.uniform(-15.0, 15.0, 3)
        end = origin + rng.uniform(-1.0, 1.0, 3)
        uav.trajectory.points_m = [origin.tolist(), end.tolist()]
        uav.rotor_rpm = float(rng.integers(1200, 1801))
        flights.append(
            Flight(source=f"flight-{i:03d}", split=str(split), request=request.model_dump())
        )
    plan = CorpusPlan(
        backend=backend, seed=seed, carriers_hz=carriers, weather=climates, flights=flights
    )
    plan.jobs()
    return plan


def _xyz_digest(x):
    rounded = np.round(np.asarray(x, dtype="<f8"), 9)
    rounded[rounded == 0] = 0.0
    return digest(rounded.tobytes())


@dataclass(frozen=True)
class _Job:
    key: str
    request: object
    source: str
    split: str
    weather_index: int
    frequencies: list[float]
    stations: list[str]
    rate: float
    samples: int
    tracks: list[str]
    layout: str

    def record(self):
        return {k: v for k, v in vars(self).items() if k != "request"} | {
            "request_sha256": digest(canonical(self.request.model_dump()))
        }


def _resolve(plan, execution):
    groups = {}

    def bind(kind, key, split):
        if groups.setdefault((kind, key), split) != split:
            raise ValueError(f"{kind} reused across splits")

    joint = plan.backend == "joint"
    if joint:
        from .joint import JointConfig, validate_joint
    clock = None
    for i, flight in enumerate(plan.flights):
        cfg = (
            JointConfig.model_validate(flight.request)
            if joint
            else SimulationConfig.model_validate(flight.request)
        )
        main = cfg.link if joint else cfg
        if not joint and (main.solver.backend != "point" or cfg.uav is None):
            raise ValueError("expected a point echo configuration")
        if main.radio.frequency_hz != plan.carriers_hz[0] or main.weather != plan.weather[0]:
            raise ValueError("request must equal the first carrier and weather condition")
        if (
            joint
            and cfg.motion.carriers_hz is not None
            and cfg.motion.carriers_hz != plan.carriers_hz
        ):
            raise ValueError("joint carrier order differs from corpus plan")
        rate = cfg.radar_rate_hz if joint else cfg.radio.sample_rate_hz
        samples = cfg.uav.samples
        if clock is None:
            clock = rate, samples
        if clock != (rate, samples):
            raise ValueError("all flights need the same radar clock")
        tracks = []
        for u in [cfg.uav, *cfg.companions]:
            _, positions, _, _ = sample_trajectory(u.trajectory, samples, rate)
            track = _xyz_digest(positions)
            bind("trajectory", track, flight.split)
            bind("trajectory", _xyz_digest(positions[::-1]), flight.split)
            tracks.append(track)
        layout = _xyz_digest(sorted(tx.position_m for tx in main.transmitters))
        bind("station layout", layout, flight.split)
        bind("source seed", main.seed, flight.split)
        stations = [tx.name for tx in main.transmitters]
        for w, weather in enumerate(plan.weather):
            axes = [plan.carriers_hz] if joint else [[hz] for hz in plan.carriers_hz]
            for a, freqs in enumerate(axes):
                q = cfg.model_copy(deep=True)
                link = q.link if joint else q
                link.weather = weather.model_copy(deep=True)
                if joint:
                    q.motion.carriers_hz = list(freqs)
                    validate_joint(q, execution=execution)
                else:
                    link.radio.frequency_hz = freqs[0]
                    validate(q, execution=execution)
                yield _Job(
                    f"{i:03d}-{w}-{a}",
                    q,
                    flight.source,
                    flight.split,
                    w,
                    list(freqs),
                    stations,
                    rate,
                    samples,
                    tracks,
                    layout,
                )


@dataclass(frozen=True)
class EchoSample:
    """Verified echo projection. Other channels remain in the native artifact directory."""

    key: str
    source: str
    split: str
    stations: tuple[str, ...]
    weather_index: int
    carrier_hz: np.ndarray
    time_s: np.ndarray
    echo: np.ndarray
    native: Path


def _native(path, job, joint):
    if joint:
        from .joint import load_joint_data

        data = load_joint_data(path)
        cfg = read(path / "request.json")
        echo, time, positions = data["echo"], data["echo_time_s"], data["uav_m"]
        frequencies = data["carrier_hz"]
        manifest = path / "joint.json"
    else:
        result = load(path)
        cfg = result.config.model_dump()
        data = result.data
        echo, time = data["echo"][None], data["time_s"]
        positions = data.get("fleet_trajectory_m", data["trajectory_m"][None])
        frequencies = np.array([float(data["frequency_hz"])])
        manifest = path / "run_manifest.json"
    if canonical(cfg) != canonical(job.request.model_dump()):
        raise ValueError(f"{job.key} does not match the requested configuration")
    if (
        echo.shape != (len(job.frequencies), len(job.stations), job.samples)
        or echo.dtype.kind != "c"
        or not np.isfinite(echo).all()
        or not np.array_equal(frequencies, job.frequencies)
        or not np.array_equal(time, np.arange(job.samples) / job.rate)
        or [_xyz_digest(t) for t in positions] != job.tracks
    ):
        raise ValueError(f"{job.key} inconsistent echo, trajectory or clock")
    sample = EchoSample(
        job.key,
        job.source,
        job.split,
        tuple(job.stations),
        job.weather_index,
        frequencies.copy(),
        time.copy(),
        echo.copy(),
        path,
    )
    receipt = job.record() | {
        "native_manifest_sha256": hash_file(manifest),
        "echo_sha256": digest(echo.astype("<c16").tobytes()),
    }
    return sample, receipt


def _engine(backend):
    package = Path(__file__).resolve().parent
    modules = [
        "base.py",
        "config.py",
        "scenes.py",
        "channels.py",
        "antennas.py",
        "bundle.py",
        "corpus.py",
        "uav/*.py",
        "weather/*.py",
        "weather/*.csv",
    ]
    if backend == "joint":
        modules += ["joint*.py", "mobility.py", "ris*.py", "layout.py", "geometry_check.py"]
    numerical = {
        p.relative_to(package).as_posix(): hash_file(p)
        for pattern in modules
        for p in package.glob(pattern)
    }
    return {
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "pydantic")},
        "engine_sha256": digest(canonical(numerical)),
    }


def _index(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "sample",
            "source",
            "split",
            "weather_index",
            "carrier_index",
            "frequency_hz",
            "station_index",
            "station",
            "samples",
            "rate_hz",
            "request_sha256",
            "echo_sha256",
        ]
    )
    for r in rows:
        for k, f in enumerate(r["frequencies"]):
            for n, name in enumerate(r["stations"]):
                writer.writerow(
                    [
                        r["key"],
                        r["source"],
                        r["split"],
                        r["weather_index"],
                        k,
                        f,
                        n,
                        name,
                        r["samples"],
                        r["rate"],
                        r["request_sha256"],
                        r["echo_sha256"],
                    ]
                )
    return out.getvalue().encode()


def _manifest(plan, build, rows):
    return {
        "schema_id": "deeptelecom-corpus-index-v1",
        "source": "simulation",
        "physical_validation": "unvalidated",
        "backend": plan.backend,
        "build_sha256": digest(canonical(build)),
        "plan_sha256": digest(canonical(plan.model_dump())),
        "index_sha256": digest(_index(rows)),
        "split_counts": dict(Counter(s.split for s in plan.flights)),
        "series": sum(len(r["stations"]) * len(r["frequencies"]) for r in rows),
        "axes": ["carrier", "station", "sample"],
        "shards": rows,
    }


def _root(root, jobs, *, complete):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a regular corpus directory")
    allowed = {"build.json", "plan.json", "manifest.json", "index.csv", *(j.key for j in jobs)}
    present = {p.name for p in root.iterdir()}
    if (
        present - allowed
        or (complete and present != allowed)
        or any((root / name).is_symlink() for name in present)
    ):
        raise ValueError("unexpected, missing or linked corpus entry")


def _admit(sample, seen):
    for signal in sample.echo.reshape(-1, sample.echo.shape[-1]):
        if not np.any(signal):
            continue
        key = digest(signal.astype("<c16").tobytes())
        if seen.setdefault(key, sample.split) != sample.split:
            raise ValueError("identical station echo across splits")


def _read(root, job, joint):
    shard = root / job.key
    if (
        shard.is_symlink()
        or not shard.is_dir()
        or {p.name for p in shard.iterdir()} != {"receipt.json", "native"}
        or any(p.is_symlink() for p in shard.rglob("*"))
    ):
        raise ValueError("invalid shard entries")
    sample, receipt = _native(shard / "native", job, joint)
    if (shard / "receipt.json").read_bytes() != canonical(receipt) + b"\n":
        raise ValueError(f"changed receipt for {job.key}")
    return sample, receipt


def _open(root, expected_sha256=None):
    if root.is_symlink():
        raise ValueError("expected a regular corpus directory")
    plan = CorpusPlan.load(root / "plan.json")
    jobs = plan.jobs()
    _root(root, jobs, complete=True)
    path = root / "manifest.json"
    if expected_sha256 and hash_file(path) != expected_sha256:
        raise ValueError("unexpected corpus manifest digest")
    build = read(root / "build.json")
    if (
        build.get("plan_sha256") != digest(canonical(plan.model_dump()))
        or (root / "plan.json").read_bytes() != canonical(plan.model_dump()) + b"\n"
    ):
        raise ValueError("corpus plan mismatch")
    manifest = read(path)
    rows = manifest["shards"]
    if not isinstance(rows, list) or len(rows) != len(jobs):
        raise ValueError("corpus shard count mismatch")
    for job, row in zip(jobs, rows, strict=True):
        expected = job.record()
        if not isinstance(row, dict) or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError("manifest grouping or request mismatch")
    if path.read_bytes() != canonical(_manifest(plan, build, rows)) + b"\n" or (
        root / "index.csv"
    ).read_bytes() != _index(rows):
        raise ValueError("corpus metadata or index mismatch")
    return plan, jobs, manifest


def iter_corpus(root, *, split=None, expected_sha256=None) -> Iterator[EchoSample]:
    """Verify before yielding each sample. A split read loads only the requested native shards."""
    if split is not None and split not in PARTS:
        raise ValueError("unknown split")
    root = Path(root)
    plan, jobs, manifest = _open(root, expected_sha256)
    seen = {}
    for job, row in zip(jobs, manifest["shards"], strict=True):
        if split is not None and job.split != split:
            continue
        sample, receipt = _read(root, job, plan.backend == "joint")
        if canonical(receipt) != canonical(row):
            raise ValueError(f"manifest no longer matches {job.key}")
        _admit(sample, seen)
        yield sample


def verify_corpus(root, *, expected_sha256=None):
    root = Path(root)
    pin = hash_file(root / "manifest.json")
    if expected_sha256 is not None and pin != expected_sha256:
        raise ValueError("unexpected corpus manifest digest")
    count = sum(1 for _ in iter_corpus(root, expected_sha256=pin))
    manifest = read(root / "manifest.json")
    if hash_file(root / "manifest.json") != pin:
        raise ValueError("corpus changed during verification")
    return dict(
        integrity="PASS",
        internal_consistency="PASS",
        physical_validation="unvalidated",
        shards=count,
        series=manifest["series"],
        split_counts=manifest["split_counts"],
        plan_sha256=manifest["plan_sha256"],
        manifest_sha256=pin,
    )


def generate_corpus(plan: CorpusPlan, out, *, resume=False, max_new=None):
    """Commit a shard only after native validation. A bounded invocation can stop between shards."""
    if max_new is not None and (type(max_new) is not int or max_new < 1):
        raise ValueError("max_new must be positive")
    plan = CorpusPlan.model_validate(plan.model_dump())
    jobs = plan.jobs(execution=True)
    root = Path(out)
    if root.exists() and not resume:
        raise FileExistsError(root)
    build = {"plan_sha256": digest(canonical(plan.model_dump())), **_engine(plan.backend)}
    root.parent.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        with TemporaryDirectory(dir=root.parent, prefix=".corpus-") as tmp:
            stage = Path(tmp) / "tree"
            stage.mkdir()
            write(stage / "plan.json", plan.model_dump())
            write(stage / "build.json", build)
            stage.rename(root)
    _root(root, jobs, complete=(root / "manifest.json").exists())
    if (root / "build.json").read_bytes() != canonical(build) + b"\n" or (
        root / "plan.json"
    ).read_bytes() != canonical(plan.model_dump()) + b"\n":
        raise ValueError("resume refused because the plan or numerical environment changed")
    joint = plan.backend == "joint"
    rows = []
    seen = {}
    created = 0
    for job in jobs:
        path = root / job.key
        if path.exists():
            sample, row = _read(root, job, joint)
            _admit(sample, seen)
        else:
            if max_new is not None and created >= max_new:
                return dict(
                    complete=False,
                    created=created,
                    verified=len(rows),
                    planned=len(jobs),
                    plan_sha256=build["plan_sha256"],
                )
            with TemporaryDirectory(dir=root.parent, prefix=".corpus-") as tmp:
                stage = Path(tmp) / "item"
                stage.mkdir()
                native = stage / "native"
                if joint:
                    from .joint import generate_joint

                    generate_joint(job.request, native)
                else:
                    generate(job.request).export(native)
                sample, row = _native(native, job, joint)
                _admit(sample, seen)
                write(stage / "receipt.json", row)
                stage.rename(path)
            created += 1
        rows.append(row)
    manifest = _manifest(plan, build, rows)
    for name, data in (("index.csv", _index(rows)), ("manifest.json", canonical(manifest) + b"\n")):
        file = root / name
        if file.exists():
            if file.read_bytes() != data:
                raise ValueError(f"changed corpus {name}")
        else:
            with TemporaryDirectory(dir=root.parent, prefix=".corpus-") as tmp:
                stage = Path(tmp) / name
                stage.write_bytes(data)
                stage.rename(file)
    return dict(
        complete=True,
        created=created,
        verified=len(rows),
        series=manifest["series"],
        split_counts=manifest["split_counts"],
        plan_sha256=manifest["plan_sha256"],
        manifest_sha256=hash_file(root / "manifest.json"),
        physical_validation="unvalidated",
    )
