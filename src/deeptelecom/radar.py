"""Static environment RT at every sampled scatterer, with reciprocal narrowband returns."""

from __future__ import annotations

import csv
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from .batch import generate_batch, verified_shards
from .bundle import hash_file, read
from .channels import db
from .city_limits import check_crop
from .config import (
    AntennaArray,
    Loader,
    RadarConfig,
    Receiver,
    SimulationConfig,
    unique,
    validate,
)
from .joint import _original
from .joint_artifacts import arrays, atomic, compare_arrays, safe_dir
from .records import EXTRAS, record, stamp
from .scenes import canonical, digest
from .uav.point import _kinematics, _phase, spectrum


def parse_radar(raw, *, is_json=False):
    if len(raw) > 2_000_000:
        raise ValueError("radar request exceeds 2 MB")
    text = raw.decode("utf-8-sig")
    value = (
        json.loads(text, object_pairs_hook=unique) if is_json else yaml.load(text, Loader=Loader)
    )
    c = RadarConfig.model_validate(value)
    c._original, c._format = raw, "json" if is_json else "yaml"
    return c


def load_radar(path):
    path = Path(path)
    with path.open("rb") as f:
        return parse_radar(f.read(2_000_001), is_json=path.suffix.lower() == ".json")


def _request(request):
    if not isinstance(request, RadarConfig):
        raise ValueError("expected a RadarConfig")
    c = RadarConfig.model_validate(request.model_dump())
    if request._original is not None:
        if request._format not in ("yaml", "json"):
            raise ValueError("unknown radar source format")
        parse_radar(request._original, is_json=request._format == "json")
        c._original, c._format = request._original, request._format
    if len(canonical(c.model_dump())) + 1 > 2_000_000:
        raise ValueError("resolved radar request exceeds 2 MB")
    return c


def _check(c):
    f = c.flight
    if f.solver.backend != "point" or f.companions:
        raise ValueError("radar requires one point-model flight")
    validate(f)
    if f.antenna != f.rx_array or f.antenna.rows * f.antenna.columns != 1:
        raise ValueError("require a reciprocal single-port antenna at each site")
    if c.rt.backend != "sionna" or c.rt.device not in ("cpu", "gpu"):
        raise ValueError("select Sionna RT and an explicit cpu or gpu device")
    if c.scene.id == "local":
        raise ValueError("radar does not accept external scene files")
    u = f.uav
    if c.start + c.frames > u.samples or c.group_frames > c.frames:
        raise ValueError("radar interval or group exceeds flight window")
    if "stft" in f.outputs and c.frames < u.window:
        raise ValueError("the selected frames cannot fill an STFT window")
    if c.blade_phase_rad is not None and any(len(x) != u.blades for x in c.blade_phase_rad):
        raise ValueError("additional phase must cover each rotor and blade")
    n = 1 + 4 * u.blades * u.points_per_blade
    if c.scatterer_weights is not None and (
        len(c.scatterer_weights) != n or not any(c.scatterer_weights)
    ):
        raise ValueError("invalid weight count or all-zero scatterer weights")
    sites = len(f.transmitters)
    if c.multistatic and sites < 2:
        raise ValueError("multistatic reception needs two or more stations")
    blocks = (c.frames + c.group_frames - 1) // c.group_frames
    rays = sites * c.rt.samples * blocks
    path_budget = c.rt.padded_paths * sites * c.frames * n
    if c.website_velocity_m_s is not None:
        if (
            c.website_data_sha256 is None
            or len(c.website_velocity_m_s) != c.frames
            or np.linalg.norm(c.website_velocity_m_s, axis=1).max()
            > u.trajectory.max_speed_m_s + 1e-9
        ):
            raise ValueError("expected bounded website velocity for each selected frame")
    calls = blocks * (sites if c.per_station else 1)
    if (
        calls > 256
        or c.group_frames * n > 256
        or max(rays, blocks * sites * c.rt.max_paths) * (1 + c.rt.max_depth) > 300_000_000
        or path_budget > 240_000_000
        or sites * n * c.frames > 2_000_000
    ):
        raise ValueError("radar receiver, path or ray budget exceeded")
    return dict(
        schema_id="deeptelecom-radar-budget-v1",
        device=c.rt.device,
        stations=sites,
        first_sample=c.start,
        frames=c.frames,
        scatterers=n,
        blocks=calls,
        rays=rays,
        max_padded_paths=path_budget,
        physical_validation="unvalidated",
    )


def _geometry(c):
    f = c.flight
    full = _kinematics(
        f.uav,
        f.radio.sample_rate_hz,
        _phase(f),
        blade_phase_rad=c.blade_phase_rad,
    )
    ids = np.arange(c.start, c.start + c.frames, dtype=np.int64)
    names = (
        "time_s",
        "trajectory_m",
        "velocity_m_s",
        "scatterer_m",
        "scatterer_velocity_m_s",
        "pitch_rad",
        "roll_rad",
        "yaw_rad",
        "rotor_phase_rad",
    )
    d = {k: full[k][ids] for k in names}
    d.update(
        (k, full[k]) for k in ("rotor_id", "blade_id", "rotor_omega_rad_s", "scatterer_weight")
    )
    if c.website_velocity_m_s is not None:
        v = np.asarray(c.website_velocity_m_s)
        rel = d["scatterer_m"] - d["trajectory_m"][:, None]
        dv = d["scatterer_velocity_m_s"] - d["velocity_m_s"][:, None]
        d["scatterer_m"] = rel.astype("f4") + d["trajectory_m"][:, None].astype("f4")
        d["scatterer_velocity_m_s"] = dv.astype("f4") + v[:, None].astype("f4")
        d["velocity_m_s"] = v
    if c.scatterer_weights is not None:
        d["scatterer_weight"] = np.asarray(c.scatterer_weights)
    d.update(
        station_m=np.asarray([site.position_m for site in f.transmitters]),
        tx_power_dbm=np.asarray(
            [
                site.power_dbm if site.power_dbm is not None else f.radio.power_dbm
                for site in f.transmitters
            ],
            dtype=float,
        ),
        sample_index=ids,
        frequency_hz=np.asarray(f.radio.frequency_hz),
    )
    for key in ("scatterer_m", "station_m"):
        check_crop(c.scene.id, d[key])
    return d


def _specs(c, d):
    """A receiver represents one scatterer at one instant. No temporal interpolation."""
    f = c.flight
    radio = f.radio.model_copy(deep=True)
    # The path solver takes the RF bandwidth. The flight rate is the slow-time clock.
    radio.sample_rate_hz = radio.bandwidth_hz
    n = len(d["scatterer_weight"])
    # Bind the shard to the float32 coordinates and velocities actually consumed by RT.
    positions = d["scatterer_m"].astype(np.float32)
    velocities = d["scatterer_velocity_m_s"].astype(np.float32)
    for first in range(0, c.frames, c.group_frames):
        end = min(first + c.group_frames, c.frames)
        targets = [
            Receiver(
                name=f"probe_{k}_{i}",
                position_m=positions[k, i].tolist(),
                velocity_m_s=velocities[k, i].tolist(),
            )
            for k in range(first, end)
            for i in range(n)
        ]
        spec = SimulationConfig(
            scene=c.scene,
            radio=radio,
            transmitters=f.transmitters,
            receivers=targets,
            antenna=f.antenna,
            rx_antenna=AntennaArray(polarization=f.antenna.polarization),
            solver=c.rt,
            propagation=c.propagation,
            weather=f.weather,
            seed=f.seed,
            outputs=["paths", "cir", "cfr", "power"],
        )
        if c.per_station:
            for site in f.transmitters:
                yield spec.model_copy(update={"transmitters": [site]})
        else:
            yield spec


def _prepare(c, execution):
    report = _check(c)
    d = _geometry(c)
    specs = list(_specs(c, d))
    for spec in specs:
        validate(spec, execution=execution)
    return report, d, specs


def validate_radar(request, *, execution=False):
    return _prepare(_request(request), execution)[0]


def _responses(c, d, specs, path):
    keys = [digest(canonical(q.model_dump())) for q in specs]
    rows = []
    records = []
    assets = env = None
    for b, receipt in verified_shards(path, keys):
        m = b.manifest
        scene = m["scene"]
        if not rows:
            assets, env = scene, m["environment"]
        if scene != assets or m["environment"] != env or scene["id"] != c.scene.id:
            raise ValueError("radar scene or runtime changed between blocks")
        if (
            env["device"] != ("cuda" if c.rt.device == "gpu" else "cpu")
            or env["dependencies"]["sionna-rt"] != "2.2.1"
        ):
            raise ValueError("unexpected radar shard runtime")
        data = b.data
        valid = data["valid"]
        reflected = np.any(data["interactions"] != 0, axis=0) & valid
        direct = valid & ~reflected
        if (
            (direct.sum(-1) > 1).any()
            or (not c.propagation.los and direct.any())
            or (not c.propagation.specular and reflected.any())
        ):
            raise ValueError("unexpected radar interactions")
        field = data["cir"][:, 0, :, 0, :]
        rows.append(
            dict(
                one_way_raw=data["a_raw"][:, 0, :, 0, :].astype(complex).sum(-1),
                one_way_los=np.where(direct, field, 0).sum(-1),
                one_way_specular=np.where(reflected, field, 0).sum(-1),
                path_count=valid.sum(-1, dtype=np.int64),
                los_visible=direct.any(-1),
            )
        )
        records.append(receipt)
    for name in rows[0]:
        if c.per_station:
            count = len(c.flight.transmitters)
            values = np.concatenate(
                [
                    np.concatenate([row[name] for row in rows[i : i + count]], axis=1)
                    for i in range(0, len(rows), count)
                ],
                axis=0,
            )
        else:
            values = np.concatenate([row[name] for row in rows], axis=0)
        d[name] = values.T.reshape(len(c.flight.transmitters), c.frames, -1)
    return assets, env, records


def _aggregate(c, d):
    # A linear transfer is reciprocal. Conjugation would erase the round-trip phase.
    los = d["one_way_los"]
    bounced = d["one_way_specular"]
    h = los + bounced
    w = d["scatterer_weight"]

    def mono(a, b):
        return (a * b * w).sum(-1)

    echo = mono(h, h)
    d.update(
        one_way=h,
        echo=echo,
        echo_raw=mono(d["one_way_raw"], d["one_way_raw"]),
        echo_los=mono(los, los),
        echo_specular=mono(bounced, bounced),
        echo_cross=2 * mono(los, bounced),
        echo_power_mw=10 ** (d["tx_power_dbm"][:, None] / 10) * abs(echo) ** 2,
        power_dbm=d["tx_power_dbm"][:, None] + db(abs(echo) ** 2),
    )
    if c.multistatic:
        d["multistatic_echo"] = np.einsum("rtn,stn,n->rst", h, h, w)
        d["multistatic_power_mw"] = (
            10 ** (d["tx_power_dbm"][None, :, None] / 10) * abs(d["multistatic_echo"]) ** 2
        )
    if "stft" in c.flight.outputs:
        fs = c.flight.radio.sample_rate_hz
        d.update(spectrum(echo, c.flight.uav, fs))
        for k in ("stft_time_s", "stft_available_s"):
            d[k] += c.start / fs
    return d


def axes():
    result = {}

    def group(names, labels):
        for name in names.split():
            result[name] = labels.split()

    group("frequency_hz", "")
    group("station_m", "station xyz")
    group("tx_power_dbm", "station")
    group("time_s sample_index pitch_rad yaw_rad roll_rad", "sample")
    group("trajectory_m velocity_m_s", "sample xyz")
    group("rotor_phase_rad", "sample rotor")
    group("rotor_omega_rad_s", "rotor")
    group("scatterer_m scatterer_velocity_m_s", "sample scatterer xyz")
    group("rotor_id blade_id scatterer_weight", "scatterer")
    group(
        "one_way_raw one_way_los one_way_specular path_count los_visible one_way",
        "station sample scatterer",
    )
    group(
        "echo echo_raw echo_los echo_specular echo_cross echo_power_mw power_dbm", "station sample"
    )
    group("multistatic_echo multistatic_power_mw", "receiving_bs transmitting_bs sample")
    group("stft stft_db", "station doppler frame")
    group("stft_frequency_hz", "doppler")
    group("stft_time_s stft_available_s", "frame")
    return result


def _csv(c, d):
    stream = io.StringIO(newline="")
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(["sample", "time_s", "station", "valid_paths", "visible_points", "power_dbm"])
    for k, index in enumerate(d["sample_index"]):
        for j, tx in enumerate(c.flight.transmitters):
            p = d["power_dbm"][j, k]
            w.writerow(
                [
                    index,
                    f"{d['time_s'][k]:.12g}",
                    tx.name,
                    d["path_count"][j, k].sum(),
                    d["los_visible"][j, k].sum(),
                    f"{p:.9f}" if np.isfinite(p) else "",
                ]
            )
    return stream.getvalue().encode()


def _report(path, c, prepared, *, verify=False, stamp_info=None):
    report, d, specs = prepared
    scene, env, receipts = _responses(c, d, specs, path / "environment")
    _aggregate(c, d)
    data = path / "data.npz"
    summary = path / "summary.csv"
    if verify:
        d = compare_arrays(data, d)
        if summary.read_bytes() != _csv(c, d):
            raise ValueError("radar summary mismatch")
    else:
        arrays(data, d)
        atomic(summary, lambda f: f.write(_csv(c, d)))
    report["assets"] = scene
    meta = dict(
        schema_id="deeptelecom-radar-result-v1",
        physical_validation="unvalidated",
        status="complete",
        request_sha256=hash_file(path / "request.json"),
        data_sha256=hash_file(data),
        summary_sha256=hash_file(summary),
        budget=report,
        runtime=env,
        environment=receipts,
        axes={k: axes()[k] for k in d},
        echo_shape=list(d["echo"].shape),
        paths=int(d["path_count"].sum()),
        visible_cells=int(d["los_visible"].sum()),
        assumptions="Linear scalar reciprocal channel. One independent RT receiver per scatterer and sample. No RCS calibration, clutter, mutual coupling, noise or inter-snapshot path interpolation.",
        **stamp_info,
    )
    return record(path, c, meta, {"data.npz": d}, joint=True, verify=verify), d


_REQUIRED = EXTRAS | {"radar.json", "request.json", "summary.csv", "data.npz", "environment"}


def generate_radar(request, out, *, resume=False):
    """Generate an immutable radar run. Completed ray blocks are resumable."""
    start = time.perf_counter()
    c = _request(request)
    path = Path(out)
    inputs = {"request.json": canonical(c.model_dump()) + b"\n", **_original(c)}
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        safe_dir(path, _REQUIRED | inputs.keys())
        for name, raw in inputs.items():
            file = path / name
            if not file.is_file() or file.read_bytes() != raw:
                raise ValueError("resume requires identical radar input")
        if (path / "radar.json").is_file():
            return verify_radar(path)
    prepared = _prepare(c, True)
    if not path.exists():
        path.mkdir(parents=True)
        for name, raw in inputs.items():
            atomic(path / name, lambda f, data=raw: f.write(data))
    info = {}
    if os.name == "nt" and c.rt.device == "cpu" and len(prepared[2]) > 1:
        from ._radar_worker import execute

        info["worker"] = execute(path, len(prepared[2]), resume)
    else:
        generate_batch(prepared[2], path / "environment", resume=resume)
    return _report(path, c, prepared, stamp_info=dict(**stamp(start), **info))[0]


def _source(path):
    c = load_radar(path / "request.json")
    for fmt in ("json", "yaml"):
        src = path / ("original." + fmt)
        if src.is_file():
            original = load_radar(src)
            c._original, c._format = original._original, fmt
            break
    return c


def _verified(path, expected):
    path = Path(path)
    safe_dir(path, _REQUIRED | {"original.yaml", "original.json"})
    if expected is not None and hash_file(path / "radar.json") != expected:
        raise ValueError("unexpected radar digest")
    c = _source(path)
    safe_dir(path, _REQUIRED | set(_original(c)), complete=True)
    if (path / "request.json").read_bytes() != canonical(c.model_dump()) + b"\n":
        raise ValueError("noncanonical radar input")
    m = read(path / "radar.json")
    for name in ("request.json", "data.npz", "summary.csv"):
        if hash_file(path / name) != m[Path(name).stem + "_sha256"]:
            raise ValueError("changed radar artifact " + name)
    info = {k: m[k] for k in ("run_id", "created_utc", "elapsed_s")}
    prepared = _prepare(c, False)
    if "worker" in m:
        from ._radar_worker import check_receipt

        check_receipt(m["worker"], len(prepared[2]))
        if c.rt.device != "cpu" or m["runtime"]["os"] != "Windows" or len(prepared[2]) < 2:
            raise ValueError("incompatible radar worker")
        info["worker"] = m["worker"]
    return _report(path, c, prepared, verify=True, stamp_info=info)


def verify_radar(path, *, expected_sha256=None):
    return _verified(path, expected_sha256)[0]


def load_radar_data(path, *, expected_sha256=None):
    return _verified(path, expected_sha256)[1]


def replay_radar(path, out, *, expected_sha256=None):
    verify_radar(path, expected_sha256=expected_sha256)
    return generate_radar(_source(Path(path)), out)
