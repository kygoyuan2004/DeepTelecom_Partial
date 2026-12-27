"""Shared, non-circular provenance for joint and Generate-compatible runs."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from uuid import UUID, uuid4

import numpy as np

from .bundle import inventory
from .config import RadarConfig, SignalConfig
from .joint_artifacts import atomic
from .scenes import asset_record, canonical, digest

EXTRAS = {
    "resolved_config.json",
    "config.json",
    "run_manifest.json",
    "checksums.sha256",
    "validation.json",
    "data",
    "logs",
    "figures",
    "report.md",
    "metadata.json",
}


def stamp(start):
    return {
        "run_id": uuid4().hex,
        "created_utc": datetime.now(UTC).isoformat(),
        "elapsed_s": time.perf_counter() - start,
    }


def _chart(values, title, xlabel):
    """Power diagnostics drawn from stored fields. Never interpolate a disconnected sample."""
    values = np.asarray(values)
    n = len(values)
    finite = np.isfinite(values)
    good = values[finite]
    low = float(5 * np.floor(good.min() / 5)) if good.size else -100.0
    high = max(low + 5.0, float(5 * np.ceil(good.max() / 5)) if good.size else 0.0)
    line = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="360" viewBox="0 0 860 360">',
        '<rect width="860" height="360" fill="#f7f9fa"/>',
        '<g fill="#192f40" font-family="system-ui,sans-serif" font-size="13">',
        f'<text x="69" y="34" font-size="18" font-weight="600">{title}</text>',
        '<text x="810" y="34" text-anchor="end">Simulation</text>',
    ]
    for tick in range(5):
        y = 56 + tick * 59.0
        label = high - (high - low) * tick / 4
        line.extend(
            [
                f'<path d="M70 {y}H810" stroke="#d2dce0"/>',
                f'<text x="61" y="{y + 5}" text-anchor="end">{label:.1f}</text>',
            ]
        )
    for j in np.unique(np.linspace(0, n - 1, 6, dtype=int)):
        x = 70 + 740 * j / max(1, n - 1)
        line.append(f'<text x="{x:.2f}" y="314" text-anchor="middle">{j + 1}</text>')
    line.append(f'<text x="440" y="344" text-anchor="middle">{xlabel}</text>')
    points = []
    if not good.size:
        line.append('<text x="440" y="172" text-anchor="middle">No detected link</text>')
    for j in range(n + 1):
        if j < n and finite[j]:
            x = 70 + 740 * j / max(1, n - 1)
            y = 56 + 236 * (high - values[j]) / (high - low)
            points.append(f"{x:.2f},{y:.2f}")
            if n < 80 or ((j == 0 or not finite[j - 1]) and (j == n - 1 or not finite[j + 1])):
                line.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#007870"/>')
        elif points:
            line.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="#007870" stroke-width="2.3"/>'
            )
            points = []
    return ("\n".join(line + ["</g></svg>"]) + "\n").encode()


def _json(obj):
    return canonical(obj) + b"\n"


def _contents(path, c, meta, groups, *, joint):
    run = meta["run_id"]
    if (
        UUID(run).hex != run
        or not np.isfinite(meta["elapsed_s"])
        or meta["elapsed_s"] < 0
        or datetime.fromisoformat(meta["created_utc"]).utcoffset() != UTC.utcoffset(None)
    ):
        raise ValueError("invalid run identity, timestamp or elapsed time")
    resolved = c.model_dump()
    files = {"resolved_config.json": _json(resolved)}
    radar = isinstance(c, RadarConfig)
    signal = isinstance(c, SignalConfig)
    if signal:
        query = c.channel
        scene = meta["budget"]["assets"]
        solver = dict(name="signal", environment=resolved["channel"]["solver"])
        propagation = query.propagation.model_dump()
        weather = query.weather.model_dump()
        seed = query.seed
        stats = meta["metrics"]
        d = groups["data.npz"]
        title = "Static waveform propagation and pilot recovery"
        with np.errstate(divide="ignore"):
            field = 10 * np.log10(np.mean(abs(d["rx_sqrt_mw"]) ** 2, axis=-1))
        x = "Receiver index"
        forecast = "Unspread received IQ power including noise (dBm)"
        files["config.json"] = _json(resolved)
        files["metadata.json"] = _json(
            dict(
                data_type="synthetic",
                axes=meta["axes"],
                run_id=run,
                sites=[t.name for t in query.transmitters],
                receivers=[r.name for r in query.receivers],
                frequency_hz=query.radio.frequency_hz,
                sample_rate_hz=query.radio.sample_rate_hz,
                physical_validation="unvalidated",
                limitations=meta["limitations"],
            )
        )
        input_hash = digest(files["config.json"])
    elif radar:
        query = c.flight
        scene = meta["budget"]["assets"]
        solver = dict(name="radar", environment=resolved["rt"])
        propagation = dict(
            **c.propagation.model_dump(), reciprocity=True, cooperative=c.multistatic
        )
        weather = query.weather.model_dump()
        seed = query.seed
        d = groups["data.npz"]
        stats = dict(
            frames=len(d["time_s"]),
            sites=len(d["station_m"]),
            valid_paths=meta["paths"],
            visible_cells=meta["visible_cells"],
            echo_nonzero=int(np.count_nonzero(d["echo"])),
        )
        title = "Multipath UAV radar"
        field = d["power_dbm"][0]
        x = "Sample in the selected interval"
        forecast = "Monostatic received power (dBm), first station"
        files["config.json"] = _json(resolved)
        files["metadata.json"] = _json(
            dict(
                data_type="synthetic",
                axes=meta["axes"],
                run_id=run,
                sites=[t.name for t in query.transmitters],
                target=query.uav.name,
                frequency_hz=query.radio.frequency_hz,
                sample_rate_hz=query.radio.sample_rate_hz,
                physical_validation="unvalidated",
                assumptions=meta["assumptions"],
            )
        )
        input_hash = digest(files["config.json"])
    elif joint:
        query = c.link
        scene = meta["budget"].get("city") or asset_record(query.scene)
        solver = dict(name="joint", link=query.solver.model_dump(), environment=resolved["rt"])
        propagation = dict(
            **query.propagation.model_dump(),
            rt_specular=c.rt is not None,
            point_scattering=c.scatter,
            radar_panel=c.radar_panel,
            cooperative=c.multistatic,
        )
        weather = query.weather.model_dump()
        seed = query.seed
        d = groups["data.npz"]
        stats = dict(
            carriers=len(d["carrier_hz"]),
            frames=len(d["time_s"]),
            echo_samples=len(d["echo_time_s"]),
            active_downlink=int(np.count_nonzero(d["cfr"])),
            radar_pairs=meta["budget"]["radar_pairs"],
            max_sum_error=float(
                np.max(
                    abs(
                        d["cfr"]
                        - d["direct_cfr"]
                        - d["specular_cfr"]
                        - d["ris_cfr"]
                        - d["scatter_cfr"].sum(axis=2)
                    )
                )
            ),
        )
        title = "Joint downlink and radar"
        field = d["band_gain_db"][0, :, 0, 0]
        x = "Channel frame"
        forecast = "Coherent band gain (dB), first carrier, UE 1 and BS 1"
        files["config.json"] = _json(resolved)
        files["metadata.json"] = _json(
            dict(
                data_type="synthetic",
                axes=meta["axes"],
                run_id=run,
                tx=[b.name for b in query.transmitters],
                rx=[b.name for b in query.receivers],
                targets=[u.name for u in (c.uav, *c.companions)],
                carriers_hz=d["carrier_hz"].tolist(),
                physical_validation="unvalidated",
            )
        )
        input_hash = digest(files["config.json"])
    else:
        scene = meta["assets"]
        solver = dict(
            name="official-city", device=meta["preflight"]["device"], cpu_threads=c.cpu_threads
        )
        propagation = c.propagation.model_dump()
        weather = {"enabled": False}
        seed = c.seed
        stats = meta["report"]
        title = "Generate city channel"
        d = groups["channels.npz"]
        field = np.where(d["linked"][:, 0], d["path_gain_db"][:, 0], -np.inf)
        x = "Receiver index"
        forecast = "Incoherent path gain (dB), BS 1"
        input_hash = meta["config_sha256"]
    validation = dict(
        run_id=run,
        physical_validation="unvalidated",
        source="simulation",
        checks=stats,
        scope="Internal consistency and declared solver assumptions only",
    )
    files["validation.json"] = _json(validation)
    files["logs/events.json"] = _json(
        dict(run_id=run, elapsed_s=meta["elapsed_s"], phase="solved", backend=solver)
    )
    files["figures/gain.svg"] = _chart(field, forecast, x)
    files["report.md"] = (
        f"# {title}\n\nRun {run} on {scene['id']}. The result is synthetic and physically unvalidated.\n\n"
        "The [configuration](resolved_config.json) identifies the requested radio model and seed. "
        "See the [tensor index](data/index.json), [validation report](validation.json) and [summary](summary.csv).\n\n"
        "![First link](figures/gain.svg)\n"
    ).encode()
    files["data/index.json"] = _json(
        index(groups, joint, definitions=meta["axes"] if radar or signal else None)
    )
    env = meta["runtime"]
    record = dict(
        schema_id="deeptelecom-run-v1",
        kind=solver["name"],
        **{key: meta[key] for key in ("run_id", "created_utc", "elapsed_s")},
        input_file="config.json",
        input_sha256=input_hash,
        resolved_sha256=digest(canonical(resolved)),
        environment=env,
        scene=scene,
        solver=solver,
        solver_version=env["dependencies"]["deeptelecom"],
        seed=seed,
        weather=weather,
        propagation=propagation,
        physical_validation="unvalidated",
        uses=["simulation"],
        parent=None,
        cache=meta.get("environment", []),
        receipt="signal.json"
        if signal
        else "radar.json"
        if radar
        else ("joint.json" if joint else "metadata.json"),
        tolerance=dict(rtol=2e-6, atol=1e-14)
        if signal
        else dict(rtol=2e-10, atol=1e-15)
        if joint
        else dict(path_length_m=0.01),
    )
    if joint:
        from .joint import _original, parse_joint
        from .radar import parse_radar
        from .signals import parse_signal

        parse_source = parse_signal if signal else parse_radar if radar else parse_joint
        for name, raw in _original(c).items():
            original = parse_source(raw, is_json=name.endswith(".json")).model_dump()
            files[name] = raw
            record.update(
                input_file=name,
                input_sha256=digest(raw),
                resolved_changes=sorted(k for k in resolved if original[k] != resolved[k]),
            )
    return files, record


def _axes(joint):
    axes = {}

    def expose(names, labels):
        for key in names.split():
            axes[key] = labels.split()

    if not joint:
        expose("a", "receiver rx_port station tx_port ray")
        expose(
            "tau_s valid doppler_hz theta_r_rad phi_r_rad theta_t_rad phi_t_rad",
            "receiver station ray",
        )
        expose("position_m velocity_m_s", "receiver xyz")
        expose("station_position_m", "station xyz")
        expose("path_gain_db received_power_dbm linked", "receiver station")
        expose("best_station best_gain_tx best_power_tx", "receiver")
        expose("vertices_m", "bounce receiver station ray xyz")
        expose("interaction", "bounce receiver station ray")
        expose("path_gain", "station row column")
        expose("cell_centers_m", "row column xyz")
        return axes
    expose("time_s frame_sample", "frame")
    expose("echo_time_s", "sample")
    expose("offsets_hz", "offset")
    expose("carrier_hz", "carrier")
    expose("power_dbm", "tx")
    expose("uav_m uav_velocity_m_s", "target sample xyz")
    expose("rotor_phase_rad", "target sample motor")
    for end, leg in [("tx", "br"), ("rx", "ru")]:
        expose(f"{end}_ypr_rad", f"frame {end} yaw_pitch_roll")
        expose(f"{end}_m {end}_velocity_m_s", f"frame {end} xyz")
        name = f"carrier frame {end} {end}_port "
        expose(end + "_port_m", name + "xyz")
        expose(f"h_{leg}", name + "offset subcell")
        expose(f"{leg}_tau_s {leg}_loss_db {leg}_visible", name + "subcell")
        expose(end + "_grid_sqrt_mw", name + "symbol offset")
    expose("noise_sqrt_mw", "carrier frame rx rx_port symbol offset")
    expose("qpsk_indices", "carrier frame tx tx_port symbol offset")
    expose("control_from_frame environment_shard", "carrier frame")
    expose("panel_m panel_normal", "carrier frame xyz")
    expose("element_m", "carrier frame subcell xyz")
    expose("element_response", "carrier frame offset subcell")
    expose("carrier_response", "carrier frame subcell")
    expose("phase_rad command_rad state_index command_voltage_v", "carrier frame row column")
    expose("panel_cut_m", "carrier frame point xyz")
    expose("panel_cut_cfr", "carrier frame strategy point")
    expose("specular_count band_gain_db", "carrier frame rx tx")
    expose("best_gain_tx best_power_tx", "carrier frame rx")
    ports = "rx rx_port tx tx_port"
    expose("direct_visible direct_tau_s direct_loss_db", "carrier frame " + ports)
    expose(
        "cfr cfr_raw coherent_power_dbm direct_cfr specular_cfr ris_cfr",
        "carrier frame " + ports + " offset",
    )
    expose("scatter_cfr", "carrier frame target " + ports + " offset")
    expose("echo echo_raw echo_without_ris echo_power_mw", "carrier tx sample")
    expose("echo_ports", "carrier tx rx_port tx_port sample")
    expose(
        "echo_by_target body_doppler_hz body_round_trip_s body_visible", "carrier target tx sample"
    )
    expose("stft stft_db", "carrier tx doppler window")
    expose("stft_frequency_hz", "carrier doppler")
    expose("stft_time_s stft_available_s", "carrier window")
    expose("multistatic_echo multistatic_raw", "carrier receiving_bs transmitting_bs sample")
    expose("multistatic_ports", "carrier receiving_bs rx_port transmitting_bs tx_port sample")
    expose(
        "multistatic_by_target bistatic_body_tau_s bistatic_body_doppler_hz",
        "carrier target receiving_bs transmitting_bs sample",
    )
    return axes


def _unit(key):
    for suffix, unit in (
        ("_sqrt_mw", "sqrt(mW)"),
        ("_rad_s", "rad/s"),
        ("_m_s", "m/s"),
        ("_dbm", "dBm"),
        ("_mw", "mW"),
        ("_db", "dB"),
        ("_hz", "Hz"),
        ("_s", "s"),
        ("_rad", "rad"),
        ("_m", "m"),
        ("_v", "V"),
    ):
        if key.endswith(suffix):
            return unit
    return "1"


def index(groups, joint, *, definitions=None):
    definitions = definitions if definitions is not None else _axes(joint)
    catalog = {}
    for filename, group in groups.items():
        fields = {}
        for key, value in group.items():
            axes = definitions[key]
            if len(axes) != value.ndim:
                raise ValueError(f"axis mismatch for {key}")
            fields[key] = dict(
                dtype=str(value.dtype), shape=list(value.shape), unit=_unit(key), axes=axes
            )
        catalog[filename] = fields
    return dict(
        schema_id="deeptelecom-tensors-v1",
        frame="xyz-z-up",
        index_base=0,
        files=catalog,
        complex="NumPy native complex, voltage transfer",
        missing="omitted when not requested or unsupported",
        no_link="best_gain_tx and best_power_tx are -1 if there is no detected link",
    )


def record(path, c, meta, groups, *, joint, verify=False):
    """The final receipt pins the manifest. Its digest and the manifest both enter checksums."""
    other, manifest = _contents(path, c, meta, groups, joint=joint)
    primary = manifest["receipt"]

    def persist(name, content):
        f = path / name
        if verify:
            if f.read_bytes() != content:
                raise ValueError(f"invalid run file {name}")
        else:
            f.parent.mkdir(exist_ok=True)
            atomic(f, lambda stream: stream.write(content))

    for filename, payload in other.items():
        persist(filename, payload)
    files = inventory(path)
    files.pop(primary, None)
    whitelist = set(other) | {"summary.csv", "config.json", *groups}
    if joint:
        whitelist.add("request.json")
        if "visibility" in meta["budget"]:
            whitelist.add("visibility.bin")
    signal = isinstance(c, SignalConfig)
    if signal:
        whitelist.update({"manifest.json", "legacy_summary.json"})
        whitelist.update(
            f"artifacts/rx{j:03}_tx{i:03}.npz"
            for j in range(len(c.channel.receivers))
            for i in range(len(c.channel.transmitters))
        )
    additional = set(files) - whitelist
    if not whitelist <= set(files) or any(
        not (joint and (signal or c.rt) and name.startswith("environment/")) for name in additional
    ):
        raise ValueError("missing or unexpected run files")
    manifest["outputs"] = files
    raw = _json(manifest)
    persist("run_manifest.json", raw)
    bound = {**meta, "run_manifest_sha256": digest(raw)}
    receipt = _json(bound)
    hashes = {name: v["sha256"] for name, v in files.items()}
    hashes.update({primary: digest(receipt), "run_manifest.json": digest(raw)})
    persist(
        "checksums.sha256",
        "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())).encode("utf8"),
    )
    persist(primary, receipt)
    return bound
