"""Downlink link budgets on the unmodified Generate radio map."""

from pathlib import Path

import numpy as np

from .bundle import hash_file
from .channels import db
from .city_channel import _load_plan
from .config import CityMapAnalysis
from .joint_artifacts import arrays, atomic, compare_arrays, emit_json, safe_dir
from .scenes import canonical

K_B = 1.380649e-23


def load_map_plan(path):
    return _load_plan(path, CityMapAnalysis)


def _derive(city, coverage, plan):
    names = [s.name for s in city.base_stations]
    muted = set(plan.disabled)
    power = set(plan.power_dbm)
    if not (muted | power) <= set(names) or len(muted) != len(plan.disabled) or muted & power:
        raise ValueError("use distinct known station names. Do not override muted transmitters")
    active = np.array([name not in muted for name in names])
    if not active.any():
        raise ValueError("activate at least one station")
    gains = coverage["path_gain"]
    if gains.size > 10_000_000:
        raise ValueError("map analysis supports at most ten million transmitter cells")
    tx = np.array([plan.power_dbm.get(s.name, s.power_dbm) for s in city.base_stations])
    rx = gains * (10.0 ** (tx / 10) * active)[:, None, None]
    best = rx.argmax(0)
    signal = rx.max(0)
    # Sum other stations directly. Subtracting the serving station loses weak interferers.
    interference = np.zeros_like(signal)
    for i, item in enumerate(rx):
        interference += np.where(best == i, 0.0, item)
    noise = (
        K_B
        * plan.thermal_temperature_k
        * city.radio.bandwidth_mhz
        * 1e9
        * 10 ** (plan.noise_figure_db / 10)
    )
    sinr = db(signal / (noise + interference))
    detected = signal > 0
    selected = np.where(detected, best, -1)
    gain_choice = np.where(detected, (gains * active[:, None, None]).argmax(0), -1)
    received = db(signal)
    served = detected & (received >= plan.min_power_dbm) & (sinr >= plan.min_sinr_db)
    return dict(
        active=active,
        tx_power_dbm=tx,
        cell_centers_m=coverage["cell_centers_m"],
        received_power_dbm=db(rx),
        best_gain_tx=gain_choice,
        best_power_tx=selected,
        serving_power_dbm=received,
        interference_mw=interference,
        sinr_db=sinr,
        detected=detected,
        covered=served,
    ), noise


def _analyze(source, out, expected, plan=None, *, verify):
    from .official import _load

    city, groups, parent = _load(source, expected)
    if "coverage.npz" not in groups:
        raise ValueError("request output.coverage_map in the original Generate run")
    folder = Path(out)
    if verify:
        safe_dir(folder, {"plan.json", "map.npz", "map.json"}, complete=True)
        plan = load_map_plan(folder / "plan.json")
    elif folder.exists():
        raise FileExistsError(folder)
    else:
        plan = CityMapAnalysis.model_validate(plan.model_dump())
    d, noise = _derive(city, groups["coverage.npz"], plan)
    request = canonical(plan.model_dump()) + b"\n"
    if verify:
        if (folder / "plan.json").read_bytes() != request:
            raise ValueError("noncanonical coverage plan")
        d = compare_arrays(folder / "map.npz", d)
    else:
        folder.mkdir(parents=True)
        atomic(folder / "plan.json", lambda f: f.write(request))
        arrays(folder / "map.npz", d)
    covered = d["covered"]
    report = dict(
        schema_id="deeptelecom-city-map-result-v1",
        parent_sha256=parent["metadata_sha256"],
        parent_run_id=parent["run_id"],
        config_sha256=hash_file(folder / "plan.json"),
        data_sha256=hash_file(folder / "map.npz"),
        physical_validation="unvalidated",
        rays_rerun=False,
        assumptions="1.5 m radio map, uniform unit-norm transmit weights, all active stations cochannel and fully loaded. No weather.",
        denominator="All grid cells, including blockage, unobserved cells and scene padding.",
        stations=[s.name for s in city.base_stations],
        spatial_axes=["y", "x"],
        station_axis=0,
        cells=int(covered.size),
        shape=list(covered.shape),
        detected=int(d["detected"].sum()),
        different_power_choice=int(np.count_nonzero(d["best_gain_tx"] != d["best_power_tx"])),
        covered=int(covered.sum()),
        fraction=float(covered.mean()),
        noise_dbm=float(db(noise)),
        covered_by_station={
            s.name: int(np.sum(covered & (d["best_power_tx"] == i)))
            for i, s in enumerate(city.base_stations)
        },
    )
    if verify:
        if (folder / "map.json").read_bytes() != canonical(report) + b"\n":
            raise ValueError("map report does not match the derived coverage")
    else:
        emit_json(folder / "map.json", report)
    return d, report


def analyze_coverage(source, plan: CityMapAnalysis, out, *, expected_sha256=None):
    """Keep the same rays while changing transmit powers and active stations."""
    return _analyze(source, out, expected_sha256, plan, verify=False)[1]


def verify_city_map(source, out, *, expected_sha256=None):
    return _analyze(source, out, expected_sha256, verify=True)[1]


def load_city_map(source, out, *, expected_sha256=None):
    return _analyze(source, out, expected_sha256, verify=True)[0]
