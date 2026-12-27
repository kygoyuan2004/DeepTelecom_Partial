"""Shared timebase for BS, UE and a mobile passive aperture.

Each frame remains a standard, individually verifiable simulation. A frequency sweep
is a stack of independent experiments. Commands are common to all receivers on one carrier.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .batch import generate_batch
from .bundle import hash_file, load, read, write
from .channels import db
from .config import Loader, MobilityPlan, SimulationConfig, unique, validate
from .config import Motion as Motion
from .ris import _basis, panel_cost
from .ris_aperture import freeze_ris
from .ris_optimize import program
from .scenes import canonical, digest
from .uav import sample_trajectory


def load_plan(path):
    path = Path(path)
    return parse_plan(path.read_bytes(), path.suffix.lower() == ".json")


def parse_plan(data: bytes, is_json: bool):
    if len(data) > 2_000_000:
        raise ValueError("mobility plan larger than 2 MB")
    data = data.decode("utf-8-sig")
    value = (
        json.loads(data, object_pairs_hook=unique) if is_json else yaml.load(data, Loader=Loader)
    )
    return MobilityPlan.model_validate(value)


def _motion(motion, plan, initial):
    times = np.arange(plan.frames) / plan.rate_hz
    rpy = motion.rpy_rad + times[:, None] * motion.rpy_rate_rad_s
    if np.max(abs(rpy)) > 1e6 or not np.isfinite(rpy).all():
        raise ValueError("angles exceed mobility budget")
    if motion.trajectory:
        _, pos, vel, speed = sample_trajectory(motion.trajectory, plan.frames, plan.rate_hz)
        if speed > motion.trajectory.max_speed_m_s:
            raise ValueError("trajectory exceeds configured speed")
    else:
        pos = np.broadcast_to(initial, rpy.shape)
        vel = np.zeros_like(pos)
    return pos, vel, rpy


def _schedule(c, plan):
    validate(c)
    if c.uav:
        raise ValueError("point UAVs use their native trajectory and sampling clock")
    if not c.ris and (
        plan.panel or plan.control != "configured" or plan.update_every != 1 or plan.latency_frames
    ):
        raise ValueError("panel movement or control requires the RIS backend")
    stations = {n.name: n for n in c.transmitters + c.receivers}
    if set(plan.nodes) - stations.keys():
        raise ValueError("unknown station in mobility plan")
    if any(any(n.velocity_m_s) for n in stations.values()):
        raise ValueError("specify motion through the mobility plan only")
    carriers = plan.carriers_hz or [c.radio.frequency_hz]
    count = len(carriers) * plan.frames
    if count > 256 or len(set(carriers)) != len(carriers):
        raise ValueError("at most 256 frame-carrier pairs and no duplicate frequencies")
    if plan.latency_frames >= plan.frames:
        raise ValueError("latency must be shorter than the sequence")
    if plan.frames / plan.rate_hz > 86400:
        raise ValueError("observation horizon above one day")
    nports = len(stations)
    size = (
        len(c.transmitters)
        * len(c.receivers)
        * c.antenna.rows
        * c.antenna.columns
        * c.rx_array.rows
        * c.rx_array.columns
    )
    if count * size * c.radio.subcarriers > 4_000_000 or count * nports > 70_000:
        raise ValueError("sequence output budget exceeded")
    if c.ris:
        if plan.control == "band_power":
            from .ris_band import check_work

            check_work(c, frames=count)
        cost = panel_cost(c)
        if (
            count * cost["leg_coefficients"] > 20_000_000
            or count * cost["cascade_products"] > 300_000_000
        ):
            raise ValueError("sequence RIS budget exceeded")
    elif count * size * c.solver.padded_paths > 8_000_000:
        raise ValueError("sequence path budget exceeded")
    paths = {name: _motion(m, plan, stations[name].position_m) for name, m in plan.nodes.items()}
    if plan.panel:
        xyz, _, angles = _motion(plan.panel, plan, c.ris.position_m)
        col, _ = _basis(c.ris)
    for freq in carriers:
        for idx in range(plan.frames):
            q = c.model_copy(deep=True)
            q.radio.frequency_hz = freq
            for node in q.transmitters + q.receivers:
                if node.name in paths:
                    pos, vel, rpy = paths[node.name]
                    node.position_m = pos[idx].tolist()
                    # Antenna angles in the simulation contract use yaw, pitch, roll.
                    node.orientation_rad = (node.orientation_rad + rpy[idx, ::-1]).tolist()
                    if not c.ris:
                        node.velocity_m_s = vel[idx].tolist()
            if plan.panel:
                R = Rotation.from_euler("xyz", angles[idx])
                q.ris.normal = R.apply(c.ris.normal).tolist()
                q.ris.column_axis = R.apply(col).tolist()
                q.ris.roll_rad = 0.0
                q.ris.position_m = xyz[idx].tolist()
            validate(q)
            yield q


def snapshots(c: SimulationConfig, plan: MobilityPlan):
    """Return frequency-major static requests and the observation index of each control."""
    plan = MobilityPlan.model_validate(plan.model_dump())
    frames = list(_schedule(c, plan))
    return _control(c, plan, frames)


def _control(c, plan, frames, select=None):
    refs = []
    for i, q in enumerate(frames):
        if not q.ris:
            refs.append(-1)
            continue
        index = i % plan.frames
        observed = max(0, index // plan.update_every * plan.update_every - plan.latency_frames)
        refs.append(observed)
        if index == 0 or refs[i - 1] != observed:
            # Resolve before mutating any frame so delayed controls use the actual past geometry.
            source = frames[i - index + observed]
            request = source.model_copy(deep=True)
            p = request.ris
            for key in _PROGRAM:
                setattr(p, key, getattr(c.ris, key))
            if select is not None and plan.control in ("optimal", "band_power"):
                selected = select(request, i - index + observed)
            elif plan.control == "band_power":
                from .ris_band import band_program

                selected = band_program(request)
            else:
                selected = program(request) if plan.control == "optimal" else freeze_ris(request)
        for key in _PROGRAM:
            setattr(q.ris, key, deepcopy(getattr(selected.ris, key)))
        validate(q)
    return frames, refs


_PROGRAM = (
    "mode",
    "phase_rad",
    "state_index",
    "codebook",
    "code_index",
    "gradient_rad",
    "direction",
    "focus_position_m",
)


def _series(c, plan, frames, refs, root):
    fcount = len(frames) // plan.frames
    fields = []
    data = []
    program = []
    states = []
    voltages = []
    for i, q in enumerate(frames):
        part = load(root / "frames" / f"{i:05}")
        if part.manifest["resolved_sha256"] != digest(canonical(q.model_dump())):
            raise ValueError("shard geometry or program does not match schedule")
        d = part.data
        fields.append(d["mimo_cfr" if q.ris else "cfr"])
        data.append([*d["tx_m"], *d["rx_m"]])
        if q.ris:
            program.append(d["command_rad"])
            states.append(d["state_index"])
            if "command_voltage_v" in d:
                voltages.append(d["command_voltage_v"])

    def stack(xs):
        return np.stack(xs).reshape(fcount, plan.frames, *np.shape(xs[0]))

    result = {
        "time_s": np.arange(plan.frames) / plan.rate_hz,
        "carrier_hz": np.array(plan.carriers_hz or [c.radio.frequency_hz]),
        "offsets_hz": d["offsets_hz"],
        "node_m": stack(data),
        "cfr": stack(fields),
    }
    powers = np.asarray(
        [t.power_dbm if t.power_dbm is not None else c.radio.power_dbm for t in c.transmitters]
    )
    result["coherent_power_dbm"] = (
        db(abs(result["cfr"]) ** 2) + powers[None, None, None, None, :, None, None]
    )
    if c.ris:
        result.update(
            command_rad=stack(program),
            state_index=stack(states),
            control_from_frame=np.asarray(refs).reshape(fcount, plan.frames),
            panel_m=stack([q.ris.position_m for q in frames]),
            panel_normal=stack([q.ris.normal for q in frames]),
            panel_column=stack([_basis(q.ris)[0] for q in frames]),
        )
        if voltages:
            result["command_voltage_v"] = stack(voltages)
    return result


def generate_sequence(c, plan, out, *, resume=False):
    """Run on a shared clock, with resumable verified per-frame shards."""
    frames, refs = snapshots(c, plan)
    root = Path(out)
    spec = {"config": c.model_dump(), "plan": plan.model_dump()}
    root.mkdir(parents=True, exist_ok=resume)
    source = root / "request.json"
    if source.exists():
        if read(source) != spec:
            raise ValueError("sequence inputs changed")
        if (root / "sequence.json").exists():
            return verify_sequence(root)
    elif any(root.iterdir()):
        raise ValueError("foreign sequence directory")
    else:
        write(source, spec)
    receipts = generate_batch(frames, root / "frames", resume=resume)
    values = _series(c, plan, frames, refs, root)
    output = root / "series.npz"
    if output.exists():
        _compare(output, values)
    else:
        np.savez_compressed(output, **values)
    manifest = dict(
        schema_id="deeptelecom-sequence-v1",
        request_sha256=hash_file(source),
        series_sha256=hash_file(output),
        receipts=receipts,
        stations=[n.name for n in c.transmitters + c.receivers],
        axes=["carrier", "time", "rx", "rx_port", "tx", "tx_port", "offset"],
        cfr_shape=list(values["cfr"].shape),
        physical_validation="unvalidated",
    )
    write(root / "sequence.json", manifest)
    return _summary(manifest)


def _compare(path, values):
    with np.load(path, allow_pickle=False) as src:
        if set(src.files) != set(values) or any(
            src[k].dtype != v.dtype or not np.array_equal(src[k], v) for k, v in values.items()
        ):
            raise ValueError("series data differ from frame data")


def _summary(manifest):
    return dict(
        shards=len(manifest["receipts"]),
        axes=manifest["axes"],
        cfr_shape=manifest["cfr_shape"],
        series_sha256=manifest["series_sha256"],
        physical_validation="unvalidated",
    )


def verify_sequence(out):
    root = Path(out)
    source = root / "request.json"
    manifest = read(root / "sequence.json")
    series = root / "series.npz"
    if (
        manifest["schema_id"] != "deeptelecom-sequence-v1"
        or manifest["physical_validation"] != "unvalidated"
        or hash_file(source) != manifest["request_sha256"]
        or hash_file(series) != manifest["series_sha256"]
    ):
        raise ValueError("sequence digest or status mismatch")
    inputs = read(source)
    c = SimulationConfig.model_validate(inputs["config"])
    plan = MobilityPlan.model_validate(inputs["plan"])
    frames, refs = snapshots(c, plan)
    values = _series(c, plan, frames, refs, root)
    _compare(series, values)
    receipts = []
    hashes = []
    for i, q in enumerate(frames):
        folder = root / "frames" / f"{i:05}"
        receipt = read(folder.with_suffix(".receipt.json"))
        record = folder / "run_manifest.json"
        if receipt != dict(
            shard=folder.name, run_id=read(record)["run_id"], manifest_sha256=hash_file(record)
        ):
            raise ValueError("receipt mismatch")
        receipts.append(receipt)
        hashes.append(digest(canonical(q.model_dump())))
    if (
        receipts != manifest["receipts"]
        or hashes != read(root / "frames/shards.json")
        or list(values["cfr"].shape) != manifest["cfr_shape"]
        or manifest["stations"] != [n.name for n in c.transmitters + c.receivers]
        or manifest["axes"] != ["carrier", "time", "rx", "rx_port", "tx", "tx_port", "offset"]
    ):
        raise ValueError("sequence metadata mismatch")
    return _summary(manifest)
