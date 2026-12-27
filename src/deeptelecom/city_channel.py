"""Deterministic post-processing of verified city ray bundles."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from .bundle import hash_file
from .channels import db, response
from .config import CityAnalysis, Loader, WeatherConfig, unique
from .joint_artifacts import arrays, atomic, compare_arrays, emit_json, safe_dir
from .scenes import canonical
from .weather import specific_attenuation


def load_analysis(path):
    return _load_plan(path, CityAnalysis)


def _load_plan(path, model):
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(100001)
    if len(raw) > 100000:
        raise ValueError("oversized analysis config")
    text = raw.decode("utf-8-sig")
    obj = (
        json.loads(text, object_pairs_hook=unique)
        if p.suffix.lower() == ".json"
        else yaml.load(text, Loader)
    )
    return model.model_validate(obj)


def geometry(d, path):
    """Recover a directed chain from the transmitter to each receiver."""
    valid = d["valid"]
    pos = d["position_m"][:, None, None, :]
    prior = d["station_position_m"][None, :, None, :]
    kind = path["interaction"]
    vectors = []
    for codes, point in zip(kind, path["vertices_m"], strict=True):
        target = np.where((codes != 0)[..., None], point, prior)
        vectors.append(target - prior)
        prior = target
    vectors.append(pos - prior)
    segments = np.where(valid[..., None, None], np.stack(vectors, axis=-2), 0.0)
    lengths = np.linalg.norm(segments, axis=-1)
    # Sionna synthetic array paths contain an ordered prefix of nonzero interactions.
    leaving = (
        np.where((kind[0] != 0)[..., None], segments[..., 0, :], segments[..., -1, :])
        if len(kind)
        else segments[..., -1, :]
    )
    arriving = -segments[..., -1, :]

    def angles(q):
        return (
            np.where(valid, np.arctan2(np.hypot(q[..., 0], q[..., 1]), q[..., 2]), 0.0),
            np.where(valid, np.arctan2(q[..., 1], q[..., 0]), 0.0),
        )

    tt, pt = angles(leaving)
    tr, pr = angles(arriving)
    elevation = np.rad2deg(
        np.arctan2(segments[..., 2], np.hypot(segments[..., 0], segments[..., 1]))
    )
    return dict(
        lengths_m=lengths, elevations_deg=elevation, theta_t=tt, phi_t=pt, theta_r=tr, phi_r=pr
    )


def _derive(city, groups, plan):
    d, p = groups["channels.npz"], groups["paths.npz"]
    fc = city.radio.frequency_ghz * 1e9
    radio = SimpleNamespace(
        frequency_hz=fc,
        bandwidth_hz=city.radio.bandwidth_mhz * 1e6,
        subcarriers=plan.subcarriers,
        offsets_hz=plan.offsets_hz,
    )
    if plan.offsets_hz is not None and (
        len(plan.offsets_hz) != radio.subcarriers
        or len(set(plan.offsets_hz)) != radio.subcarriers
        or max(abs(v) for v in plan.offsets_hz) > radio.bandwidth_hz / 2
    ):
        raise ValueError("unique offsets in the requested bandwidth must match subcarriers")
    if "raw" in plan.scenarios or not all(w.enabled for w in plan.scenarios.values()):
        raise ValueError(
            "raw is included once. Give additional scenarios distinct enabled settings"
        )
    scenarios = {"raw": WeatherConfig(), **dict(sorted(plan.scenarios.items()))}
    rows, nr, tx, nt, paths = d["a"].shape
    bands = rows * nr * nt * tx * radio.subcarriers
    if (
        len(scenarios) * (2 * bands + d["a"].size) > 15_000_000
        or rows * tx * paths * radio.subcarriers > 8_000_000
        or d["valid"].size * (1 + len(p["interaction"])) > 3_000_000
    ):
        raise ValueError("too many paths, weather settings or subcarriers for city analysis")
    # Enforce physical applicability even if no path reaches any receiver.
    for setting in scenarios.values():
        specific_attenuation(fc, setting)
    valid = d["valid"]
    rays = dict(
        valid=valid,
        a_raw=d["a"],
        tau_s=np.where(valid, d["tau_s"], 0.0).astype(float),
        **geometry(d, p),
    )
    data = dict(
        **rays,
        doppler_hz=d["doppler_hz"],
        **{
            f"solver_{angle}_rad": d[angle + "_rad"]
            for angle in ("theta_t", "phi_t", "theta_r", "phi_r")
        },
        interactions=p["interaction"],
        vertices_m=p["vertices_m"],
        tx_m=d["station_position_m"],
        rx_m=d["position_m"],
        rx_velocity_m_s=d["velocity_m_s"],
    )
    if city.receiver.mode == "route":
        data["time_s"] = np.arange(rows) * city.receiver.sample_every_s
    trace = {}
    power = np.asarray([tx.power_dbm for tx in city.base_stations])
    data["tx_power_dbm"] = power
    for weather in scenarios.values():
        config = SimpleNamespace(radio=radio, weather=weather, transmitters=city.base_stations)
        fields = response(config, rays)
        data["offsets_hz"] = fields.pop("offsets_hz")
        tau = rays["tau_s"]
        pdp = fields["pdp"]
        total = pdp.sum(-1)
        dist = np.divide(pdp, total[..., None], out=np.zeros_like(pdp), where=total[..., None] > 0)
        average = (tau * dist).sum(-1)
        fields["mean_delay_s"] = average
        fields["rms_delay_spread_s"] = np.sqrt(((tau - average[..., None]) ** 2 * dist).sum(-1))
        fields["coherent_power_dbm"] = (
            db(fields["coherent_gain"]) + power[None, None, :, None, None]
        )
        for key, value in fields.items():
            trace.setdefault(key, []).append(value)
    data.update({k: np.stack(rows) for k, rows in trace.items()})
    return data, list(scenarios)


def _summary(city, d, names):
    stream = io.StringIO(newline="")
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        [
            "scenario",
            "receiver",
            "base_station",
            "path_gain_db",
            "received_power_dbm",
            "rms_delay_spread_ns",
            "best_gain",
            "best_power",
        ]
    )
    for s, case in enumerate(names):
        for k in range(len(d["rx_m"])):
            for i, bs in enumerate(city.base_stations):
                g = d["path_gain_db"][s, k, i]
                pair = (
                    [
                        f"{g:.8f}",
                        f"{g + bs.power_dbm:.8f}",
                        f"{d['rms_delay_spread_s'][s, k, i] * 1e9:.6f}",
                    ]
                    if np.isfinite(g)
                    else ["", "", ""]
                )
                w.writerow(
                    [
                        case,
                        k + 1,
                        bs.name,
                        *pair,
                        int(d["best_gain_tx"][s, k] == i),
                        int(d["best_power_tx"][s, k] == i),
                    ]
                )
    return stream.getvalue().encode("utf8")


def _report(path, parent, d, names):
    return dict(
        schema_id="deeptelecom-city-channel-v1",
        parent_sha256=parent["metadata_sha256"],
        parent_run_id=parent["run_id"],
        config_sha256=hash_file(path / "analysis.json"),
        data_sha256=hash_file(path / "channel.npz"),
        summary_sha256=hash_file(path / "analysis.csv"),
        physical_validation="unvalidated",
        scenarios=names,
        cfr_shape=list(d["cfr"].shape),
        axes=dict(
            cir="scenario,receiver,rx_port,tx,tx_port,path",
            cfr="scenario,receiver,rx_port,tx,tx_port,offset",
            lengths_m="receiver,tx,path,segment",
            weather_loss_db="scenario,receiver,tx,path",
            path_gain_db="scenario,receiver,tx",
            pdp="scenario,receiver,tx,path",
        ),
        detection="Use valid for paths and detected for station links. Non-detection has zero energy.",
        rays_rerun=False,
    )


def _run(source, out, plan, expected_sha256, *, verify):
    from .official import _load

    city, groups, parent = _load(source, expected_sha256)
    path = Path(out)
    if verify:
        safe_dir(
            path, {"analysis.json", "channel.npz", "analysis.csv", "channel.json"}, complete=True
        )
        plan = load_analysis(path / "analysis.json")
    elif path.exists():
        raise FileExistsError(path)
    else:
        plan = CityAnalysis.model_validate(plan.model_dump())
    d, names = _derive(city, groups, plan)
    request = canonical(plan.model_dump()) + b"\n"
    if verify:
        if (path / "analysis.json").read_bytes() != request:
            raise ValueError("noncanonical city analysis plan")
        d = compare_arrays(path / "channel.npz", d)
        report = _report(path, parent, d, names)
        if (path / "analysis.csv").read_bytes() != _summary(city, d, names) or (
            path / "channel.json"
        ).read_bytes() != canonical(report) + b"\n":
            raise ValueError("city analysis mismatch")
    else:
        path.mkdir(parents=True)
        atomic(path / "analysis.json", lambda f: f.write(request))
        arrays(path / "channel.npz", d)
        atomic(path / "analysis.csv", lambda f: f.write(_summary(city, d, names)))
        report = _report(path, parent, d, names)
        emit_json(path / "channel.json", report)
    return d, report


def analyze_city(source, plan: CityAnalysis, out, *, expected_sha256=None) -> dict:
    return _run(source, out, plan, expected_sha256, verify=False)[1]


def verify_city_analysis(source, out, *, expected_sha256=None) -> dict:
    return _run(source, out, None, expected_sha256, verify=True)[1]


def load_city_channel(source, out, *, expected_sha256=None):
    return _run(source, out, None, expected_sha256, verify=True)[0]
