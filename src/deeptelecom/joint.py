"""Synchronized communication, target scattering and sensing on one immutable request."""

from __future__ import annotations

import json
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import yaml

from .channels import C, offsets
from .config import CITIES, JointConfig, Loader, Motion, unique, validate
from .mobility import _control, _schedule
from .records import EXTRAS, record, stamp
from .ris import panel_cost
from .scenes import canonical, digest

JOINT_PRESETS = ("joint", "joint_rt", "joint_air", "joint_isac", "joint_city")


def parse_joint(raw, *, is_json=False):
    if len(raw) > 2_000_000:
        raise ValueError("joint input exceeds 2 MB")
    text = raw.decode("utf-8-sig")
    value = (
        json.loads(text, object_pairs_hook=unique) if is_json else yaml.load(text, Loader=Loader)
    )
    result = JointConfig.model_validate(value)
    result._original = raw
    result._format = "json" if is_json else "yaml"
    return result


def load_joint(path):
    path = Path(path)
    with path.open("rb") as src:
        return parse_joint(src.read(2_000_001), is_json=path.suffix.lower() == ".json")


def preset_bytes(name):
    if name not in JOINT_PRESETS:
        raise ValueError("unknown joint preset")
    return files("deeptelecom").joinpath("presets", name + ".yaml").read_bytes()


def joint_preset(name="joint"):
    return parse_joint(preset_bytes(name))


def _specular(c, snapshot, stations, frame):
    q = snapshot.model_copy(deep=True)
    q.scene = c.link.scene.model_copy(deep=True)
    q.solver = c.rt.model_copy(deep=True)
    q.ris = None
    q.outputs = ["paths", "cfr", "pdp", "power"]
    q.propagation.los = False
    q.propagation.specular = True
    for node in q.transmitters + q.receivers:
        node.velocity_m_s = (
            stations[node.name].velocity[frame * (c.uav.samples // c.motion.frames)].tolist()
        )
    return q


def _request(config):
    if not isinstance(config, JointConfig):
        raise ValueError("expected a JointConfig")
    result = JointConfig.model_validate(config.model_dump())
    if config._format not in ("json", "yaml"):
        raise ValueError("unknown joint source format")
    if config._original is not None:
        parse_joint(config._original, is_json=config._format == "json")
        result._original = config._original
        result._format = config._format
    return result


def _check(c):
    link, p, u = c.link, c.motion, c.uav
    if link.solver.backend != "ris" or link.ris is None:
        raise ValueError("joint.link requires a RIS backend. Use mode off for the direct control.")
    if set(link.outputs) - {"ris", "coverage", "metadata"} or "ris" not in link.outputs:
        raise ValueError("joint link requires ris outputs")
    if c.rt is not None and (c.rt.backend != "sionna" or c.rt.max_depth < 1):
        raise ValueError("joint.rt requires a Sionna specular solver and positive depth")
    if p.control in ("optimal", "band_power") and (
        link.ris.mode != "focus" or link.ris.focus_position_m is not None
    ):
        raise ValueError(
            "optimal control requires focus on a receiver, no explicit state or override"
        )
    if link.scene.id in CITIES and c.rt is None:
        raise ValueError("joint city requires a Sionna RT environment for the mesh and reflections")
    if link.scene.id not in ("room", "blocked", "outdoor", *CITIES):
        raise ValueError("choose a procedural room, outdoor scene or supported city")
    if link.scene.id == "outdoor" and any(
        node.position_m[2] <= 0 for node in link.transmitters + link.receivers
    ):
        raise ValueError("station height must be positive")
    if u.samples % p.frames or not np.isclose(
        p.rate_hz * (u.samples // p.frames), c.radar_rate_hz, rtol=1e-12, atol=0
    ):
        raise ValueError(
            "require an integer number of radar samples per frame and equal observation duration"
        )
    carriers = p.carriers_hz or [link.radio.frequency_hz]
    if carriers[0] != link.radio.frequency_hz or len(carriers) != len(set(carriers)):
        raise ValueError("first carrier must match link.radio and carriers must be unique")
    if (
        min(carriers) < 1e9
        or max(carriers) > 100e9
        or link.radio.bandwidth_hz > min(carriers) * 0.25
    ):
        raise ValueError("invalid joint carrier or bandwidth")
    if len(carriers) * p.frames > 256:
        raise ValueError("joint frame/carrier budget exceeded")
    nodes = link.transmitters + link.receivers
    targets = [u, *c.companions]
    names = [item.name for item in nodes + targets] + [link.ris.device_id]
    if len(set(names)) != len(names):
        raise ValueError("joint devices and targets require unique names")
    if any(
        (v.samples, v.window, v.overlap, v.nfft) != (u.samples, u.window, u.overlap, u.nfft)
        for v in targets
    ):
        raise ValueError("targets must share the slow time and STFT clock")
    by_name = {v.name: v for v in targets}
    if not c.point_rcs_m2.keys() <= by_name.keys() or any(
        by_name[k].body_weight != 1 or by_name[k].blade_weight != 0 for k in c.point_rcs_m2
    ):
        raise ValueError("point_rcs_m2 needs a known unit-weight body without blade returns")
    plan = p.model_copy(deep=True)
    if len(set(c.air_receivers.values())) != len(c.air_receivers):
        raise ValueError("only one on-board receiver per target")
    for rx, air in c.air_receivers.items():
        if rx not in {r.name for r in link.receivers} or air not in by_name or rx in plan.nodes:
            raise ValueError("invalid or ambiguous air receiver binding")
        plan.nodes[rx] = Motion(trajectory=by_name[air].trajectory.model_copy(deep=True))
    for node in nodes:
        moving = plan.nodes.get(node.name)
        if moving and moving.trajectory and moving.trajectory.points_m[0] != node.position_m:
            raise ValueError("first trajectory point must match station position")
    if p.panel and p.panel.trajectory and p.panel.trajectory.points_m[0] != link.ris.position_m:
        raise ValueError("first panel trajectory point must match panel position")
    if len(canonical(c.model_dump())) > 2_000_000:
        raise ValueError("resolved joint request too large")
    if not np.isfinite(np.array(carriers)).all() or min(carriers) + min(offsets(link.radio)) <= 0:
        raise ValueError("invalid carrier or offset")
    # Limit work and stored tensors before generating a path or a rotor.
    f = len(carriers)
    t = p.frames
    b = len(link.transmitters)
    r = len(link.receivers)
    tx = link.antenna.columns * link.antenna.rows
    rx = link.rx_array.columns * link.rx_array.rows
    count = link.radio.subcarriers
    elements = link.ris.rows * link.ris.columns
    k = c.aperture_factor
    if k * max(link.ris.rows, link.ris.columns) > 128:
        raise ValueError("integration grid exceeds the panel limit")
    if p.control == "band_power":
        from .ris_band import check_work

        check_work(link, k, f * t)
    cost = panel_cost(link)
    if (
        cost["element_frequencies"] * k * k > 400000
        or cost["leg_coefficients"] * k * k > 1600000
        or cost["cascade_products"] * k * k > 60000000
    ):
        raise ValueError("aperture integration exceeds the per-frame budget")
    targets_count = sum(1 + 4 * v.blades * v.points_per_blade for v in targets)
    radar_pts = b * u.samples * targets_count
    radar_ports = u.samples * b * rx * tx * len(targets)
    tf = b * u.nfft * (1 + (u.samples - u.window) // (u.window - u.overlap))
    rays = f * t * b * c.rt.samples if c.rt else 0
    pairs = f * t * b * r * tx * rx * count
    legs = f * t * cost["leg_coefficients"] * k * k
    if c.pilots and (
        c.pilots & (c.pilots - 1) or c.pilots < b * tx or c.pilots >= c.symbols_per_frame
    ):
        raise ValueError("pilots must be a power of two covering all tx ports and leaving data")
    if c.multistatic and b < 2:
        raise ValueError("multistatic reception needs two or more stations")
    panel_terms = (
        f * elements * k * k * targets_count * (u.samples + t * count) if c.radar_panel else 0
    )
    extra_pairs = b if c.multistatic else 1
    if (
        panel_terms * max(1, b * tx, b * rx) > 64_000_000
        or elements * k * k * targets_count * count > 4_000_000
        and c.radar_panel
        or f * radar_pts * tx * rx * extra_pairs > 32_000_000
    ):
        raise ValueError("cooperative radar or aperture work budget exceeded")
    symbols = f * t * (b * tx + r * rx * 3) * count * c.symbols_per_frame
    # Conservative output allocation, not a process RSS guarantee.
    est = (
        u.samples * (b + r) * 128
        + f
        * (
            radar_pts * 32
            + radar_ports * (80 + extra_pairs * 120 if c.multistatic or c.radar_panel else 80)
            + tf * 48
            + u.samples * (len(targets) + b) * 192
        )
        + legs * 64
        + pairs * 16 * (15 + len(targets))
        + symbols * 24
        + f * t * (elements * 64 + targets_count * (r * rx + b * tx) * 32 + 8192)
        + (f * t * b * r * tx * rx * c.rt.padded_paths * 160 if c.rt else 0)
    )
    if (
        u.samples * (b + r) > 1000000
        or f * radar_pts * max(tx, rx) > 12000000
        or f * radar_pts * tx * rx > 32000000
        or f * tf > 4000000
        or legs > 12000000
        or pairs > 2000000
        or symbols > 5000000
        or pairs * targets_count > 90000000
        or pairs * elements * k * k > 300000000
        or rays > 20000000
        or est > 512 * 1024**2
    ):
        raise ValueError("joint allocation or work budget exceeded")
    summary = dict(
        frames=t,
        carriers=f,
        links=b * r,
        echo_samples=u.samples,
        samples_per_frame=u.samples // t,
        rays=rays,
        estimated_bytes=est,
        physical_validation="unvalidated",
        target_points=targets_count,
        radar_pairs=b * extra_pairs,
        panel_target_terms=panel_terms,
        pilot_symbols=c.pilots,
        panel_commands=elements,
        tx_ports=tx,
        rx_ports=rx,
    )
    return plan, summary


def _prepare(c, *, execution):
    from .joint_fields import check_geometry, station_tracks

    plan, report = _check(c)
    # Embedded surfaces stay opaque for the analytic legs. RT alone consumes the material.
    link = c.link.model_copy(deep=True)
    if link.scene.id in CITIES:
        # Only analytic validation uses the outdoor contract. All actual visibility
        # queries are intercepted by the city mesh. RT receives the original scene.
        link.scene.id = "outdoor"
    if c.rt is not None:
        link.scene.material = None
        for wall in link.scene.surfaces:
            wall.material = None
    validate(link)
    stations = station_tracks(c, plan)
    check_geometry(c, stations)
    for k, frame in enumerate(_schedule(link, plan)):
        if c.rt:
            t = k % plan.frames
            if c.link.scene.id in CITIES:
                from .city_limits import check_crop
                from .ris import _cut, _layout, _reference

                r, v, _, _ = _reference(frame)
                _, rx = _layout(frame)
                check_crop(
                    c.link.scene.id, _cut(frame.ris.normal, rx[r, v], frame.ris.cut_half_span_m)
                )
                if frame.ris.focus_position_m is not None:
                    check_crop(c.link.scene.id, frame.ris.focus_position_m)
            rt = _specular(c, frame, stations, t)
            validate(rt, execution=execution)
    return link, plan, stations, report


def validate_joint(config, *, execution=False):
    return _prepare(_request(config), execution=execution)[-1]


def _rays(c, frames, stations, path, *, generate, resume):
    """Store each distinct RT geometry once. Recovery uses ordinary, verified RT bundles."""
    if not c.rt:
        return [], []
    from .batch import generate_batch, verified_shards

    specs = {}
    keys = []
    for i, frame in enumerate(frames):
        rt = _specular(c, frame, stations, i % c.motion.frames)
        key = digest(canonical(rt.model_dump()))
        specs[key] = rt
        keys.append(key)
    if generate:
        generate_batch(specs.values(), path, resume=resume)
    values = {}
    receipt = []
    for i, (bundle, row) in enumerate(verified_shards(path, specs)):
        key = bundle.manifest["resolved_sha256"]
        receipt.append(row)
        d = bundle.data
        if np.any(d["valid"] & ~np.any(d["interactions"] != 0, axis=0)):
            raise ValueError("direct rays must not be duplicated by the specular solver")
        dry = np.einsum(
            "ritjp,rtpf->ritjf",
            d["a_raw"].astype(complex),
            np.exp(-2j * np.pi * d["tau_s"][..., None] * d["offsets_hz"]),
        )
        values[key] = (i, d["cfr"], dry, d["valid"].sum(-1), d["cir"].sum(-1))
    return [values[k] for k in keys], receipt


def _grid(c, data):
    h = data["cfr"]
    nc, nf, nr, r, nt, t, q = h.shape
    rng = np.random.default_rng(np.random.SeedSequence([c.link.seed, 318]))
    shape = (nc, nf, nt, t, c.symbols_per_frame, q)
    labels = rng.integers(4, size=shape, dtype=np.uint8)
    if c.pilots:
        from scipy.linalg import hadamard

        pilots = hadamard(c.pilots)[: nt * t].reshape(nt, t, c.pilots, 1)
        labels[..., : c.pilots, :] = np.where(pilots == 1, 0, 2)
    # Total simultaneous transmitter power is split evenly across tones and ports.
    scale = np.sqrt(10 ** (data["power_dbm"] / 10) / (t * q))
    symbols = (
        np.exp(1j * (np.pi / 4 + labels * (np.pi / 2))) * scale[None, None, :, None, None, None]
    )
    noiseless = np.einsum("abrituf,abtusf->abrisf", h, symbols)
    base = np.zeros_like(noiseless)
    if c.noise_dbm is not None:
        base = (rng.normal(size=base.shape) + 1j * rng.normal(size=base.shape)) * np.sqrt(
            10 ** (c.noise_dbm / 10) / 2
        )
    return dict(
        qpsk_indices=labels,
        tx_grid_sqrt_mw=symbols,
        rx_grid_sqrt_mw=noiseless + base,
        noise_sqrt_mw=base,
    )


def _best(g):
    return np.where(g.max(-1) > 0, g.argmax(-1), -1)


def _compute(c, path, *, generate=False, resume=False, retrace_device=None):
    from .joint_city import overlay

    _check(c)
    with overlay(c, path, generate=generate, retrace_device=retrace_device) as mesh:
        d, receipts, report = _solve_joint(c, path, generate=generate, resume=resume)
        if mesh is not None:
            if not mesh.tested:
                raise ValueError("city mesh was not used")
            report.update(
                city=mesh.record,
                mesh_segments=mesh.tested,
                mesh_blocked=mesh.blocked,
                visibility=mesh.finish(),
            )
            from .bundle import read

            for receipt in receipts:
                stamp = read(path / "environment" / receipt["shard"] / "run_manifest.json")
                if stamp["scene"] != mesh.record:
                    raise ValueError("visibility and specular mesh assets differ")
        return d, receipts, report


def _solve_joint(c, path, *, generate, resume):
    from .channels import db
    from .joint_fields import geometry, radar, scattered
    from .ris import RISBackend
    from .ris_aperture import refine_ris
    from .weather import WeatherConfig

    link, plan, stations, report = _prepare(c, execution=generate)
    frames = list(_schedule(link, plan))
    traced, receipts = _rays(
        c, frames, stations, path / "environment", generate=generate, resume=resume
    )
    targets = geometry(c)
    stride = report["samples_per_frame"]

    def select(q, i):
        from .ris import _reference
        from .ris_optimize import program

        ref = _reference(q)
        background = complex(traced[i][4][ref]) if c.rt else 0j
        if c.scatter:
            carrier = q.model_copy(deep=True)
            carrier.radio.subcarriers = 1
            carrier.radio.offsets_hz = None
            d = RISBackend().solve(carrier)
            _, scatter = scattered(c, carrier, d, targets, (i % plan.frames) * stride)
            background += complex(scatter.sum(0)[ref][0])
        if plan.control == "band_power":
            from .ris_band import band_program

            r, _, t, _ = ref
            band = traced[i][1][r, :, t].copy() if c.rt else None
            if c.scatter:
                _, all_scatter = scattered(
                    c, q, RISBackend().solve(q), targets, (i % plan.frames) * stride
                )
                addition = all_scatter.sum(0)[r, :, t]
                band = addition if band is None else band + addition
            return band_program(
                q,
                carrier_background=background,
                band_background=band,
                integration_factor=c.aperture_factor,
            )
        return program(q, background=background, integration_factor=c.aperture_factor)

    frames, refs = _control(link, plan, frames, select)
    grid = np.arange(plan.frames) * stride
    freqs = np.array(plan.carriers_hz or [link.radio.frequency_hz])
    powers = np.array(
        [
            t.power_dbm if t.power_dbm is not None else link.radio.power_dbm
            for t in link.transmitters
        ]
    )
    data = dict(
        carrier_hz=freqs,
        offsets_hz=offsets(link.radio),
        power_dbm=powers,
        time_s=grid / c.radar_rate_hz,
        echo_time_s=targets[0][1]["time_s"],
        frame_sample=grid,
        uav_m=np.stack([g["trajectory_m"] for _, g in targets]),
        uav_velocity_m_s=np.stack([g["velocity_m_s"] for _, g in targets]),
        rotor_phase_rad=np.stack([g["rotor_phase_rad"] for _, g in targets]),
        control_from_frame=np.array(refs).reshape(len(freqs), plan.frames),
    )
    for side, nodes in (("tx", link.transmitters), ("rx", link.receivers)):
        for key, attr in (("m", "position"), ("velocity_m_s", "velocity"), ("ypr_rad", "ypr")):
            data[f"{side}_{key}"] = np.stack(
                [getattr(stations[n.name], attr)[grid] for n in nodes], axis=1
            )
    trace = {}
    for idx, frame in enumerate(frames):
        k = idx % plan.frames
        sample = grid[k]
        for key, nodes in (("tx_m", frame.transmitters), ("rx_m", frame.receivers)):
            if not np.allclose([s.position_m for s in nodes], data[key][k], rtol=0, atol=1e-9):
                raise ValueError("radar and downlink station clocks disagree")
        step = frame if c.aperture_factor == 1 else refine_ris(frame, c.aperture_factor)
        d = RISBackend().solve(step)
        clear = d
        if link.weather.enabled:
            dry_frame = step.model_copy(deep=True)
            dry_frame.weather = WeatherConfig()
            clear = RISBackend().solve(dry_frame)

        def panel(x):
            return np.einsum(
                "rvfn,tufn->rvtuf", x["all_h_ru"], x["all_h_br"] * x["element_response"]
            )

        dry, wet = scattered(c, step, d, targets, sample, clear)
        direct = d["mimo_direct"]
        if c.rt:
            shard, env, env_clear, npaths, _ = traced[idx]
        else:
            shard = -1
            env = env_clear = np.zeros_like(direct)
            npaths = np.zeros((len(frame.receivers), len(frame.transmitters)), dtype=int)
        ris = panel(d)
        h = direct + env + ris + wet.sum(axis=0)
        clean = clear["mimo_direct"] + env_clear + panel(clear) + dry.sum(axis=0)
        result = dict(
            cfr=h,
            cfr_raw=clean,
            direct_cfr=direct,
            specular_cfr=env,
            ris_cfr=ris,
            scatter_cfr=wet,
            environment_shard=shard,
            specular_count=npaths,
            direct_visible=d["visible_direct"],
            br_visible=d["visible_br"],
            ru_visible=d["visible_ru"],
            direct_tau_s=d["direct_tau_s"],
            panel_m=frame.ris.position_m,
            panel_normal=frame.ris.normal,
            tx_port_m=d["tx_port_m"],
            rx_port_m=d["rx_port_m"],
            element_m=d["element_m"],
            h_br=d["all_h_br"],
            h_ru=d["all_h_ru"],
            element_response=d["element_response"],
            carrier_response=d["carrier_response"],
            phase_rad=d["phase_rad"][:: c.aperture_factor, :: c.aperture_factor],
            br_tau_s=d["all_distance_br_m"] / C,
            ru_tau_s=d["all_distance_ru_m"] / C,
            direct_loss_db=d["direct_loss_db"],
            br_loss_db=d["all_loss_br_db"],
            ru_loss_db=d["all_loss_ru_db"],
        )
        for key in ("command_rad", "state_index", "command_voltage_v"):
            if key in d:
                result[key] = d[key][:: c.aperture_factor, :: c.aperture_factor]
        if "coverage" in link.outputs:
            result.update(panel_cut_m=d["coverage_m"], panel_cut_cfr=d["coverage_cfr"])
        for key, value in result.items():
            trace.setdefault(key, []).append(value)
    for key, rows in trace.items():
        data[key] = np.stack(rows).reshape(len(freqs), plan.frames, *np.shape(rows[0]))
    radar_runs = [radar(c, fc, stations, targets) for fc in freqs]
    if c.radar_panel or c.multistatic:
        from .joint_cooperative import cooperative

        for i, run in enumerate(radar_runs):
            cooperative(c, i, stations, targets, data, run)
    data.update({key: np.stack([run[key] for run in radar_runs]) for key in radar_runs[0]})
    data["echo_power_mw"] = abs(data["echo"]) ** 2 * 10 ** (powers[None, :, None] / 10)
    del radar_runs
    data["coherent_power_dbm"] = (
        db(abs(data["cfr"]) ** 2) + powers[None, None, None, None, :, None, None]
    )
    gain = np.mean(abs(data["cfr"]) ** 2, axis=(3, 5, 6))
    data["band_gain_db"] = db(gain)
    data["best_gain_tx"] = _best(gain)
    data["best_power_tx"] = _best(gain * 10 ** (powers / 10))
    data.update(_grid(c, data))
    return data, receipts, report


def _csv(c, d):
    import csv
    from io import StringIO

    f = StringIO(newline="")
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        (
            "carrier_hz",
            "frame",
            "time_s",
            "receiver",
            "x_m",
            "y_m",
            "z_m",
            "base_station",
            "path_gain_db",
            "received_power_dbm",
            "best_station",
            "best_power_station",
        )
    )
    for i, fc in enumerate(d["carrier_hz"]):
        for j, t in enumerate(d["time_s"]):
            for r, rx in enumerate(c.link.receivers):
                for k, tx in enumerate(c.link.transmitters):
                    gain = d["band_gain_db"][i, j, r, k]
                    live = np.any(d["cfr"][i, j, r, :, k])
                    w.writerow(
                        [
                            fc,
                            j,
                            t,
                            rx.name,
                            *d["rx_m"][j, r],
                            tx.name,
                            f"{gain:.9f}" if live else "",
                            f"{gain + d['power_dbm'][k]:.9f}" if live else "",
                            int(k == d["best_gain_tx"][i, j, r]),
                            int(k == d["best_power_tx"][i, j, r]),
                        ]
                    )
    return f.getvalue().encode("utf8")


def _original(c):
    if c._original is not None and c._original != canonical(c.model_dump()) + b"\n":
        return {"original." + c._format: c._original}
    return {}


def _with_source(path):
    c = load_joint(path / "request.json")
    for fmt in ("yaml", "json"):
        saved = path / ("original." + fmt)
        if saved.is_file():
            initial = load_joint(saved)
            c._original, c._format = initial._original, initial._format
            break
    return c


def _files(c):
    return (
        EXTRAS
        | {"request.json", "data.npz", "summary.csv", "joint.json"}
        | set(_original(c))
        | ({"environment"} if c.rt else set())
        | ({"visibility.bin"} if c.link.scene.id in CITIES else set())
    )


def _manifest(path, d, receipts, report, env):
    from .bundle import hash_file

    return dict(
        schema_id="deeptelecom-joint-result-v1",
        status="complete",
        physical_validation="unvalidated",
        request_sha256=hash_file(path / "request.json"),
        data_sha256=hash_file(path / "data.npz"),
        summary_sha256=hash_file(path / "summary.csv"),
        cfr_shape=list(d["cfr"].shape),
        echo_shape=list(d["echo"].shape),
        axes=dict(
            cfr="carrier,frame,rx,rx_port,tx,tx_port,offset",
            scatter_cfr="carrier,frame,target,rx,rx_port,tx,tx_port,offset",
            echo="carrier,tx,sample",
            echo_ports="carrier,tx,rx_port,tx_port,sample",
            multistatic_echo="carrier,receiving_bs,transmitting_bs,sample",
            multistatic_ports="carrier,receiving_bs,rx_port,transmitting_bs,tx_port,sample",
            tx_grid_sqrt_mw="carrier,frame,tx,tx_port,symbol,offset",
            rx_grid_sqrt_mw="carrier,frame,rx,rx_port,symbol,offset",
            h_br="carrier,frame,tx,tx_port,offset,subcell",
            h_ru="carrier,frame,rx,rx_port,offset,subcell",
        ),
        runtime=env,
        environment=receipts,
        budget=report,
    )


def generate_joint(config, out, *, resume=False):
    """Simulate one joint experiment. The final manifest is the completion marker."""
    from .bundle import runtime
    from .joint_artifacts import arrays, atomic, safe_dir

    start = time.perf_counter()
    c = _request(config)
    path = Path(out)
    raw = canonical(c.model_dump()) + b"\n"
    request = path / "request.json"
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        safe_dir(path, _files(c))
        if not request.is_file() or request.read_bytes() != raw:
            raise ValueError("resume requires the same joint request")
        for name, content in _original(c).items():
            if not (path / name).is_file() or (path / name).read_bytes() != content:
                raise ValueError("resume requires identical original input bytes")
        if (path / "joint.json").exists():
            return verify_joint(path)
    else:
        validate_joint(c, execution=True)
        path.mkdir(parents=True)
        for name, content in _original(c).items():
            atomic(path / name, lambda f, source=content: f.write(source))
        atomic(request, lambda f: f.write(raw))
    d, receipts, report = _compute(c, path, generate=True, resume=resume)
    env_config = c.link.model_copy(deep=True)
    if c.rt:
        env_config.solver = c.rt
    arrays(path / "data.npz", d)
    atomic(path / "summary.csv", lambda f: f.write(_csv(c, d)))
    manifest = _manifest(path, d, receipts, report, runtime(env_config))
    return record(path, c, dict(**manifest, **stamp(start)), {"data.npz": d}, joint=True)


def _verified(out, expected=None, *, retrace_device=None):
    from .bundle import hash_file, read, runtime
    from .joint_artifacts import compare_arrays, safe_dir

    path = Path(out)
    if expected is not None and hash_file(path / "joint.json") != expected:
        raise ValueError("unexpected joint manifest digest")
    src = path / "request.json"
    safe_dir(
        path,
        EXTRAS
        | {
            "request.json",
            "original.yaml",
            "original.json",
            "data.npz",
            "summary.csv",
            "joint.json",
            "visibility.bin",
            "environment",
        },
    )
    c = _with_source(path)
    safe_dir(path, _files(c), complete=True)
    if src.read_bytes() != canonical(c.model_dump()) + b"\n":
        raise ValueError("joint request is not canonical")
    m = read(path / "joint.json")
    for name, key in (
        ("data.npz", "data"),
        ("summary.csv", "summary"),
        ("request.json", "request"),
    ):
        if m.get(key + "_sha256") != hash_file(path / name):
            raise ValueError(f"changed joint artifact {name}")
    env = m["runtime"]
    if (
        not isinstance(env, dict)
        or set(env) != set(runtime(c.link))
        or env["device"] != ("cuda" if c.rt and c.rt.device == "gpu" else "cpu")
    ):
        raise ValueError("invalid joint runtime")
    # Recheck all deterministic equations against the saved, verified ray shards.
    d, receipts, report = _compute(c, path, retrace_device=retrace_device)
    truth = _manifest(path, d, receipts, report, env)
    truth.update({k: m[k] for k in ("run_id", "elapsed_s", "created_utc")})
    loaded = compare_arrays(path / "data.npz", d)
    if (path / "summary.csv").read_bytes() != _csv(c, loaded):
        raise ValueError("joint summary mismatch")
    return record(path, c, truth, {"data.npz": loaded}, joint=True, verify=True), loaded


def verify_joint(out, *, expected_sha256=None, retrace_device=None):
    """Recompute from saved ray and visibility decisions. Optionally re-test every mesh segment."""
    return _verified(out, expected_sha256, retrace_device=retrace_device)[0]


def load_joint_data(out, *, expected_sha256=None):
    return _verified(out, expected_sha256)[1]


def replay_joint(out, destination, *, expected_sha256=None):
    verify_joint(out, expected_sha256=expected_sha256)
    return generate_joint(_with_source(Path(out)), destination)
