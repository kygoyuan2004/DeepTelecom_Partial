"""Add a controlled, visible passive aperture to verified Generate frequency responses."""

import csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .bundle import hash_file, read, runtime
from .channels import C, db
from .city_channel import _load_plan, load_analysis, load_city_channel
from .city_limits import check_crop
from .config import (
    CityRISPlan,
    SceneSpec,
    SimulationConfig,
    SolverConfig,
    WeatherConfig,
    validate,
)
from .joint_artifacts import arrays, atomic, compare_arrays, emit_json, safe_dir
from .joint_city import overlay
from .mobility import _control
from .official import load_official
from .ris import RISBackend, _reference, panel_cost
from .ris_aperture import refine_ris
from .ris_optimize import program
from .scenes import canonical


def load_city_ris_plan(path):
    return _load_plan(path, CityRISPlan)


def _orientation(station):
    if station.look_at_m is None:
        return np.deg2rad([station.azimuth_deg or 0, station.downtilt_deg, 0]).tolist()
    x, y, z = np.subtract(station.look_at_m, station.position_m)
    return [float(np.arctan2(y, x)), float(np.arctan2(-z, np.hypot(x, y))), 0.0]


def _frames(city, positions, weather, frequencies, plan):
    """Prepare one link per sample. The parent already includes LOS and all RT mechanisms."""
    if len(positions) > 256:
        raise ValueError("city RIS supports at most 256 receiver positions")
    if city.receiver.mode == "points" and (plan.update_every != 1 or plan.latency_frames):
        raise ValueError("an unordered point set has no controller time axis")
    if plan.update_every > len(positions) or plan.latency_frames >= len(positions):
        raise ValueError("city RIS control window exceeds the number of positions")
    p = plan.ris
    if p.device_id in {"UE", *(s.name for s in city.base_stations)}:
        raise ValueError("duplicate panel name")
    if plan.control in ("optimal", "band_power") and (
        p.mode != "focus" or p.focus_position_m is not None
    ):
        raise ValueError("optimal control requires focus on a receiver")
    if p.focus_position_m is not None:
        check_crop(city.scene.name, p.focus_position_m)
    if (
        city.base_station_antenna.polarization != city.receiver.antenna.polarization
        or city.receiver.antenna.polarization not in ("V", "H")
    ):
        raise ValueError("RIS requires matching V or H polarization")
    sample = SimulationConfig(
        scene=dict(id="outdoor"),
        solver=dict(backend="ris"),
        propagation=dict(los=False),
        outputs=["ris"],
        radio=dict(
            frequency_hz=city.radio.frequency_ghz * 1e9,
            bandwidth_hz=city.radio.bandwidth_mhz * 1e6,
            sample_rate_hz=city.radio.bandwidth_mhz * 1e6,
            subcarriers=len(frequencies),
            offsets_hz=frequencies.tolist(),
        ),
        transmitters=[
            dict(
                name=bs.name,
                position_m=bs.position_m,
                power_dbm=bs.power_dbm,
                orientation_rad=_orientation(bs),
            )
            for bs in city.base_stations
        ],
        receivers=[dict(name="UE", position_m=positions[0].tolist())],
        antenna=city.base_station_antenna.model_dump(),
        rx_antenna=city.receiver.antenna.model_dump(),
        seed=city.seed,
        weather=weather,
        ris=p,
    )
    cost = panel_cost(sample)
    factor = plan.aperture_factor
    jobs = len(positions) * factor**2
    if (
        cost["leg_coefficients"] * jobs > 12_000_000
        or cost["cascade_products"] * jobs > 120_000_000
        or cost["mimo_coefficients"] * len(positions) > 2_000_000
        or factor * max(p.rows, p.columns) > 128
    ):
        raise ValueError("city RIS budget exceeded")
    if plan.control == "band_power":
        from .ris_band import check_work

        check_work(sample, plan.aperture_factor, len(positions))
    frames = []
    for x in positions:
        q = sample.model_copy(deep=True)
        q.receivers[0].position_m = x.tolist()
        validate(q)
        frames.append(q)
    return frames


def _solve(frames, plan, base, carrier):
    """Use one shared state per position, across stations, antenna ports and offsets."""
    factor = plan.aperture_factor

    def select(q, i):
        _, v, t, u = _reference(q)
        if plan.control == "band_power":
            from .ris_band import band_program

            return band_program(
                q,
                carrier_background=complex(carrier[i, v, t, u]),
                band_background=base[i, :, t],
                integration_factor=factor,
            )
        return program(q, background=complex(carrier[i, v, t, u]), integration_factor=factor)

    first = frames[0].model_copy(deep=True)
    clock = SimpleNamespace(frames=len(frames), **plan.model_dump(exclude={"ris"}))
    resolved, indices = _control(first, clock, frames, select)
    table = {}
    d = {}
    for i, q in enumerate(resolved):
        r = RISBackend().solve(refine_ris(q, factor) if factor > 1 else q)
        if np.any(r["mimo_direct"]):
            raise ValueError("duplicate direct contribution")
        for name, value in dict(
            element_m=r["element_m"],
            tx_port_m=r["tx_port_m"],
            h_br=r["all_h_br"],
            tau_br_s=r["all_distance_br_m"] / C,
            br_visible=r["visible_br"],
            loss_br_db=r["all_loss_br_db"],
        ).items():
            if i == 0:
                d[name] = value
            elif not np.array_equal(value, d[name]):
                raise ValueError("an unchanging panel leg changed between positions")
        fields = dict(
            rx_port_m=r["rx_port_m"][0],
            h_ru=r["all_h_ru"][0],
            tau_ru_s=r["all_distance_ru_m"][0] / C,
            loss_ru_db=r["all_loss_ru_db"][0],
            ru_visible=r["visible_ru"][0],
            element_response=r["element_response"],
            carrier_response=r["carrier_response"],
            ris_cfr=r["mimo_cfr"][0],
            cut_m=r["coverage_m"],
            isolated_cut_cfr=r["coverage_cfr"][1],
        )
        for name in ("phase_rad", "state_index", "command_rad", "command_voltage_v"):
            if name in r:
                fields[name] = r[name][::factor, ::factor]
        for name, value in fields.items():
            table.setdefault(name, []).append(value)
    d.update({name: np.stack(batch) for name, batch in table.items()})
    if d["ris_cfr"].shape != base.shape:
        raise ValueError("incompatible antenna map")
    d.update(
        control_from_frame=np.array(indices, dtype=np.int64),
        background_cfr=base,
        cfr=base + d["ris_cfr"],
    )
    power = np.asarray([station.power_dbm for station in first.transmitters])
    for key, h in (("off", base), ("on", d["cfr"])):
        gain = (abs(h) ** 2).mean(axis=(1, 3, 4))
        received = power[None, :] + db(gain)
        d[key + "_power_dbm"] = received
        d[key + "_best_tx"] = np.where(gain.max(-1) > 0, received.argmax(-1), -1)
    return d


def _csv(city, d):
    stream = io.StringIO(newline="")
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        ["position", "base_station", "program_position", "off_power_dbm", "on_power_dbm", "gain_db"]
    )
    for k, observed in enumerate(d["control_from_frame"]):
        for t, station in enumerate(city.base_stations):
            a, b = d["off_power_dbm"][k, t], d["on_power_dbm"][k, t]
            w.writerow(
                [
                    k + 1,
                    station.name,
                    int(observed) + 1,
                    f"{a:.7f}" if np.isfinite(a) else "",
                    f"{b:.7f}" if np.isfinite(b) else "",
                    f"{b - a:.7f}" if np.isfinite((a, b)).all() else "",
                ]
            )
    return stream.getvalue().encode("utf8")


def _run(source, channel, out, plan, device, pin, channel_pin, *, verify):
    source, channel, path = Path(source), Path(channel), Path(out)
    if verify:
        safe_dir(
            path,
            {"assist.json", "plan.json", "visibility.bin", "summary.csv", "assisted.npz"},
            complete=True,
        )
        meta = read(path / "assist.json")
        plan = load_city_ris_plan(path / "plan.json")
        worker = meta["device"]
        env = meta["runtime"]
    else:
        if path.exists():
            raise FileExistsError(path)
        plan = CityRISPlan.model_validate(plan.model_dump())
        worker = device
    if worker not in ("gpu", "cpu"):
        raise ValueError("choose cpu or gpu")
    parent_digest = hash_file(channel / "channel.json")
    if channel_pin is not None and channel_pin != parent_digest:
        raise ValueError("unexpected city analysis digest")
    parent = load_city_channel(source, channel, expected_sha256=pin)
    city = load_official(source)
    meta_parent = read(source / "metadata.json")
    if hash_file(channel / "channel.json") != parent_digest:
        raise ValueError("analysis changed while reading")
    names = read(channel / "channel.json")["scenarios"]
    if plan.scenario not in names:
        raise ValueError("unknown weather scenario")
    index = names.index(plan.scenario)
    study = load_analysis(channel / "analysis.json")
    weather = WeatherConfig() if plan.scenario == "raw" else study.scenarios[plan.scenario]
    frames = _frames(city, parent["rx_m"], weather, parent["offsets_hz"], plan)
    rt = SolverConfig(backend="sionna", device=worker)
    context = SimpleNamespace(rt=rt, link=SimpleNamespace(scene=SceneSpec(id=city.scene.name)))
    if not verify:
        env = runtime(SimpleNamespace(solver=rt))
    if (
        env["device"] != {"cpu": "cpu", "gpu": "cuda"}[worker]
        or env["dependencies"]["sionna-rt"] != "2.2.1"
    ):
        raise ValueError("invalid mesh runtime")
    with overlay(
        context,
        path,
        generate=not verify,
        retrace_device=device if verify else None,
        assets=meta_parent["assets"],
    ) as mesh:
        if mesh.record != meta_parent["assets"]:
            raise ValueError("panel and parent require the same city mesh")
        d = _solve(frames, plan, parent["cfr"][index], parent["cir"][index].sum(-1))
        if not verify:
            path.mkdir(parents=True)
        journal = mesh.finish()
    d.update(
        offsets_hz=parent["offsets_hz"],
        position_m=parent["rx_m"],
        tx_m=parent["tx_m"],
        tx_power_dbm=parent["tx_power_dbm"],
    )
    if "time_s" in parent:
        d["time_s"] = parent["time_s"]
    request = canonical(plan.model_dump()) + b"\n"
    if verify:
        if (path / "plan.json").read_bytes() != request:
            raise ValueError("noncanonical panel analysis plan")
        d = compare_arrays(path / "assisted.npz", d)
        if (path / "summary.csv").read_bytes() != _csv(city, d):
            raise ValueError("incorrect assisted summary")
    else:
        atomic(path / "plan.json", lambda f: f.write(request))
        arrays(path / "assisted.npz", d)
        atomic(path / "summary.csv", lambda f: f.write(_csv(city, d)))
    a, b = d["off_power_dbm"], d["on_power_dbm"]
    both = np.isfinite(a) & np.isfinite(b)
    report = dict(
        schema_id="deeptelecom-city-ris-result-v1",
        device=worker,
        runtime=env,
        physical_validation="unvalidated",
        parent_run_id=meta_parent["run_id"],
        parent_sha256=hash_file(source / "metadata.json"),
        analysis_sha256=parent_digest,
        plan_sha256=hash_file(path / "plan.json"),
        data_sha256=hash_file(path / "assisted.npz"),
        summary_sha256=hash_file(path / "summary.csv"),
        visibility=journal,
        scene=mesh.record,
        scenario=plan.scenario,
        stations=[s.name for s in city.base_stations],
        axes=dict(
            cfr="position rx_port tx tx_port frequency",
            h_br="tx tx_port frequency subcell",
            h_ru="position rx_port frequency subcell",
            element_response="position frequency subcell",
            phase_rad="position row column",
        ),
        cfr_shape=list(d["cfr"].shape),
        carrier_hz=city.radio.frequency_ghz * 1e9,
        supported_links=int(both.sum()),
        new_links=int((~np.isfinite(a) & np.isfinite(b)).sum()),
        lost_links=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
        improved=int((b[both] > a[both]).sum()),
        degraded=int((b[both] < a[both]).sum()),
        different_winner=int(np.sum(d["off_best_tx"] != d["on_best_tx"])),
        purpose="Synthetic, shared scalar aperture. Full RT background plus exactly one RIS cascade. No mutual scattering.",
        power="Per-station mean over receive ports, TX ports and tones after coherent combination. No inter-station power sum.",
    )
    if verify:
        if (path / "assist.json").read_bytes() != canonical(report) + b"\n":
            raise ValueError("inconsistent panel and city report")
    else:
        emit_json(path / "assist.json", report)
    return d, report


def assist_city(
    source,
    channel,
    plan: CityRISPlan,
    out,
    *,
    device="cpu",
    expected_sha256=None,
    channel_sha256=None,
):
    """Use the given weather scenario and a co-polar panel, retaining every RT contribution."""
    return _run(source, channel, out, plan, device, expected_sha256, channel_sha256, verify=False)[
        1
    ]


def verify_city_ris(
    source, channel, out, *, expected_sha256=None, channel_sha256=None, retrace_device=None
):
    return _run(
        source, channel, out, None, retrace_device, expected_sha256, channel_sha256, verify=True
    )[1]


def load_city_ris(source, channel, out, *, expected_sha256=None, channel_sha256=None):
    return _run(source, channel, out, None, None, expected_sha256, channel_sha256, verify=True)[0]
