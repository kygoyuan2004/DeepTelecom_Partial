"""Explicit physics conversion for data-only UAV exports from DeepTelecom."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import hash_file, load, read, write
from .config import CITIES, JointConfig, SimulationConfig, Transmitter, validate
from .joint import load_joint, load_joint_data, validate_joint
from .joint_artifacts import safe_dir
from .official_uav_io import RATE, N, OfficialUAV, read_package
from .official_uav_motion import reconstruct, summary
from .scenes import canonical, digest
from .uav import UAV

MODELS = ("free-space-point", "joint", "joint-city")


def load_official_uav(source, *, expected_sha256=None) -> OfficialUAV:
    """Read and cross-check one website ZIP or data directory without running its code."""
    pack = read_package(source)
    if expected_sha256 is not None and pack.data_sha256 != expected_sha256:
        raise ValueError("website data does not match the expected digest")
    reconstruct(pack)
    return pack


def validate_official_uav(pack):
    """Compare the seeded kinematic model to every exported snapshot."""
    return summary(pack, reconstruct(pack))


def _parts(pack, stations):
    flight = reconstruct(pack)
    r, sc = pack.run, pack.scenario
    if r.class_id == "single_blade_v0":
        raise ValueError("isolated blade is geometry-only. The platform model requires a quadrotor")
    if sc.points_per_blade > 16:
        raise ValueError("more than 16 points per blade is geometry-only")
    if sc.calibrated_materials_json:
        raise ValueError("edited city materials cannot be transferred to the local echo model")
    labels = list(stations or [st.id for st in pack.stations])
    lookup = {st.id: st for st in pack.stations}
    if len(labels) != len(set(labels)) or not set(labels) <= lookup.keys():
        raise ValueError("duplicate or missing station")
    # Match the common initial phase in the source. Blade-specific offsets,
    # noise, and pointwise random weight jitter are intentionally not fitted.
    base_phase = np.random.default_rng(flight.seed).uniform(0.0, 2 * np.pi)
    offsets = (np.rad2deg(flight.initial_phase - base_phase) + np.arange(4) * 90) % 360
    uav = UAV(
        trajectory=flight.trajectory(),
        samples=N,
        rotor_rpm=flight.rpm,
        rotor_phase_offsets_deg=offsets.tolist(),
        blade_radius_m=flight.radius_m,
        arm_m=sc.rotor_arm_length_m,
        points_per_blade=sc.points_per_blade,
        pitch_deg=flight.pitch_deg,
        window=sc.stft_window_size,
        overlap=sc.stft_overlap,
        nfft=sc.stft_nfft,
    )
    nodes = [Transmitter(name=name, position_m=lookup[name].scenario.position) for name in labels]
    return flight, nodes, uav


def point_config(pack, *, model, power_dbm, stations=()) -> SimulationConfig:
    """Translate the flight and selected monostatic stations to the free-space point solver."""
    if model != "free-space-point":
        raise ValueError("select free-space-point explicitly. Sionna RT 2.0.1 is not used")
    flight, nodes, uav = _parts(pack, stations)
    c = SimulationConfig.model_validate(
        dict(
            scene=dict(id="outdoor"),
            solver=dict(backend="point", device="cpu"),
            radio=dict(
                frequency_hz=pack.run.carrier_frequency_hz, sample_rate_hz=RATE, power_dbm=power_dbm
            ),
            transmitters=nodes,
            uav=uav,
            seed=flight.seed,
            outputs=["echo", "stft", "trajectory"],
        )
    )
    validate(c)
    return c


def joint_config(pack, template, *, model, power_dbm, stations=()) -> JointConfig:
    """Transfer flight and station geometry into an explicitly supplied platform scenario."""
    if not isinstance(template, JointConfig) or model not in ("joint", "joint-city"):
        raise ValueError("provide an explicit joint model and template")
    c = JointConfig.model_validate(template.model_dump())
    flight, nodes, uav = _parts(pack, stations)
    link = c.link
    if model == "joint-city":
        if link.scene.id != pack.scenario.scene_name or c.rt is None or c.rt.backend != "sionna":
            raise ValueError("joint-city requires a matching city and Sionna RT 2.2.1 template")
    elif link.scene.id in CITIES:
        raise ValueError("a city template requires the explicit joint-city model")
    if c.companions or c.point_rcs_m2 or c.radar_rate_hz != RATE:
        raise ValueError("use one target without RCS substitutions and a 20 kHz radar clock")
    if c.motion.carriers_hz and len(c.motion.carriers_hz) > 1:
        raise ValueError("choose a single-carrier joint template")
    old = link.transmitters
    if len(old) > len(nodes):
        raise ValueError("the template has more BS roles than the selection. Align the roles first")
    if {x.name for x in old + nodes} & c.motion.nodes.keys() or any(
        any(x.velocity_m_s) for x in old
    ):
        raise ValueError("the exported stations are stationary")
    roles = {src.name: dst.name for src, dst in zip(old, nodes, strict=False)}
    for src, dst in zip(old, nodes, strict=False):
        dst.orientation_rad = src.orientation_rad
    uav.name = c.uav.name
    for rx in link.receivers:
        if rx.associated_tx:
            if rx.associated_tx not in roles:
                raise ValueError("unresolved transmitter association in the template")
            rx.associated_tx = roles[rx.associated_tx]
        if c.air_receivers.get(rx.name) == uav.name:
            rx.position_m = uav.trajectory.points_m[0].copy()
    if link.ris is not None and link.ris.target_tx:
        if link.ris.target_tx not in roles:
            raise ValueError("unresolved panel transmitter in the template")
        link.ris.target_tx = roles[link.ris.target_tx]
    c.uav = uav
    link.transmitters = nodes
    link.radio.power_dbm = power_dbm
    link.radio.frequency_hz = pack.run.carrier_frequency_hz
    if c.motion.carriers_hz:
        c.motion.carriers_hz = [link.radio.frequency_hz]
    link.seed = flight.seed
    c = JointConfig.model_validate(c.model_dump())
    validate_joint(c)
    return c


def _convert(pack, model, power_dbm, template, stations):
    options = dict(model=model, power_dbm=power_dbm, stations=stations)
    if model == "free-space-point":
        if template is not None:
            raise ValueError("free-space-point does not accept a joint template")
        return point_config(pack, **options)
    return joint_config(pack, template, **options)


def _mapping(pack, c, model, template):
    joint = isinstance(c, JointConfig)
    link = c.link if joint else c
    limits = [
        "No execution of exported scripts or reproduction of Sionna RT 2.0.1.",
        "The local rotor model omits individual blade phase noise, random weight jitter and echo AWGN.",
        "Velocities follow the timestamped positions, including CSV rounding.",
        "Plot limits and the upstream CIR sampling frequency do not define the local radar clock.",
        "Transmitted power is supplied separately. There is no calibration transfer.",
    ]
    if joint:
        limits.append(
            "The platform template defines UE, RIS, antennas, propagation and communication noise."
        )
    else:
        limits.append("Independent monostatic free-space returns with no city mesh or reflections.")
    if joint and c.rt:
        limits.append(
            "Sionna RT 2.2.1 computes the communication environment. Radar legs use the platform model."
        )
    return dict(
        schema_id="official-uav-mapping-v1",
        source=validate_official_uav(pack),
        model=model,
        local_scene=link.scene.id,
        local_rt="2.2.1" if joint and c.rt else None,
        tx_power_dbm=link.radio.power_dbm,
        station_ids=[s.name for s in link.transmitters],
        template_sha256=digest(canonical(template.model_dump())) if joint else None,
        config_sha256=digest(canonical(c.model_dump())),
        limitations=limits,
        physical_validation="unvalidated",
    )


def _check(path, pack, c, model, template):
    joint = isinstance(c, JointConfig)
    if joint:
        if canonical(read(path / "request.json")) != canonical(c.model_dump()):
            raise ValueError("joint request differs from the website conversion")
        d = load_joint_data(path)
        t, xyz = d["echo_time_s"], d["uav_m"][0]
        manifest = path / "joint.json"
    else:
        saved = load(path)
        if canonical(saved.config.model_dump()) != canonical(c.model_dump()):
            raise ValueError("point request differs from the website conversion")
        d = saved.data
        t, xyz = d["time_s"], d["trajectory_m"]
        manifest = path / "run_manifest.json"
    sites = c.link.transmitters if joint else c.transmitters
    if not np.array_equal(t, np.arange(N) / RATE) or not np.array_equal(xyz, pack.positions_m):
        raise ValueError("local simulation does not preserve the exported motion clock")
    if not np.allclose(d["tx_m"], [node.position_m for node in sites], rtol=0, atol=1e-9):
        raise ValueError("local transmitter positions differ from the website")
    return dict(
        **_mapping(pack, c, model, template),
        manifest_sha256=hash_file(manifest),
        clock_exact=True,
        position_error_to_csv_m=0.0,
        echo_shape=list(d["echo"].shape),
        stft_shape=list(d["stft"].shape),
        nonzero_echo_samples=int(np.count_nonzero(d["echo"])),
    )


def generate_official_uav(pack, out, *, model, power_dbm, template=None, stations=()):
    """Publish an ordinary platform result plus an independently checkable compatibility report."""
    c = _convert(pack, model, power_dbm, template, stations)
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".uav-") as tmp:
        folder = Path(tmp) / "run"
        result = folder / "result"
        from .api import run as run_request

        run_request(c, result)
        mapping = _check(result, pack, c, model, template)
        write(folder / "mapping.json", mapping)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        folder.rename(out)
    return dict(**mapping, mapping_sha256=hash_file(out / "mapping.json"))


def verify_official_uav(
    pack, out, *, model, power_dbm, template=None, stations=(), expected_sha256=None
):
    c = _convert(pack, model, power_dbm, template, stations)
    out = Path(out)
    safe_dir(out, {"result", "mapping.json"}, complete=True)
    path = out / "mapping.json"
    if not path.is_file() or path.stat().st_size > 128_000:
        raise ValueError("invalid UAV mapping")
    pin = hash_file(path)
    if expected_sha256 is not None and pin != expected_sha256:
        raise ValueError("unexpected UAV mapping digest")
    mapping = _check(out / "result", pack, c, model, template)
    if path.read_bytes() != canonical(mapping) + b"\n":
        raise ValueError("changed UAV compatibility report")
    return dict(**mapping, mapping_sha256=pin)


def radar_config(
    pack,
    *,
    power_dbm,
    frames=64,
    start=0,
    group_frames=1,
    samples=1000000,
    max_paths=1000000,
    per_station=True,
    device="cpu",
    stations=(),
    multistatic=False,
):
    """Use the website flight and its blade perturbations in the current RT solver.

    Samples and grouping are explicit simulator choices. The upstream executable,
    noise stream and environment are not used.
    """
    from .config import RadarConfig
    from .official_uav_motion import radar_kinematics, scatter_parameters
    from .radar import validate_radar

    flight = point_config(pack, model="free-space-point", power_dbm=power_dbm, stations=stations)
    phases, weights = scatter_parameters(pack)
    sc = pack.scenario
    if (
        sc.rt_diffuse_reflection
        or sc.rt_refraction
        or sc.rt_diffraction
        or sc.rt_edge_diffraction
        or sc.rt_snapshot_stride != 1
        or not sc.scene_merge_shapes
    ):
        raise ValueError("selected website mechanisms are unavailable in radar-v1")
    if frames < flight.uav.window:
        flight.outputs.remove("stft")
    request = RadarConfig(
        flight=flight,
        scene=dict(id=sc.scene_name),
        propagation=dict(los=sc.rt_los, specular=sc.rt_specular_reflection),
        rt=dict(
            backend="sionna",
            device=device,
            max_depth=sc.rt_max_depth,
            max_paths=max_paths,
            samples=samples,
        ),
        start=start,
        frames=frames,
        group_frames=group_frames,
        multistatic=multistatic,
        per_station=per_station,
        website_velocity_m_s=radar_kinematics(pack, start, frames).tolist(),
        blade_phase_rad=phases.tolist(),
        scatterer_weights=weights.tolist(),
        website_data_sha256=pack.data_sha256,
    )
    validate_radar(request)
    return request


def _radar_parser(ops):
    cmd = ops.add_parser(
        "radar-config",
        help="Convert a quadrotor to current reciprocal RT. Stationary sites, no noise, synthetic single ports.",
    )
    cmd.add_argument("path", type=Path)
    cmd.add_argument("--data-sha256")
    cmd.add_argument("--station", action="append", default=[])
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--power-dbm", type=float, required=True)
    cmd.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    cmd.add_argument("--samples", type=int, default=1_000_000)
    cmd.add_argument(
        "--max-paths",
        type=int,
        default=1_000_000,
        help="Candidate paths per source, shared by receivers in this group",
    )
    cmd.add_argument(
        "--combine-stations", action="store_true", help="Share one RT solve across stations"
    )
    cmd.add_argument("--start", type=int, default=0)
    cmd.add_argument("--frames", type=int, default=64)
    cmd.add_argument("--group-frames", type=int, default=1)
    cmd.add_argument("--multistatic", action="store_true")


def _export_radar(args, pack):
    from .radar import validate_radar

    c = radar_config(
        pack,
        power_dbm=args.power_dbm,
        device=args.device,
        stations=args.station,
        start=args.start,
        frames=args.frames,
        group_frames=args.group_frames,
        samples=args.samples,
        max_paths=args.max_paths,
        per_station=not args.combine_stations,
        multistatic=args.multistatic,
    )
    if args.out.suffix.lower() != ".json":
        raise ValueError("write the converted radar configuration as JSON")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(canonical(c.model_dump()) + b"\n")
    return dict(
        website_data_sha256=pack.data_sha256,
        plan_sha256=hash_file(args.out),
        preflight=validate_radar(c),
        outputs=c.flight.outputs,
        upstream_synthetic_array=pack.scenario.rt_synthetic_array,
        solver_synthetic_array=True,
        candidate_paths_per_source=c.rt.max_paths,
        padded_paths_per_link=c.rt.padded_paths,
        per_station=c.per_station,
        group_frames=c.group_frames,
        transfer="Single isotropic V port at the phase centre. Current solver uses synthetic arrays and explicit ray budget. No additive noise.",
        upstream_rt="2.0.1",
        local_rt="2.2.1",
    )


def register(sub):
    command = sub.add_parser(
        "official-uav", help="Read website UAV data and explicitly select local physics"
    )
    ops = command.add_subparsers(dest="uav_op", required=True)
    _radar_parser(ops)
    for mode in ("inspect", "convert", "generate", "verify"):
        p = ops.add_parser(mode)
        p.add_argument("path", type=Path, help="website ZIP or data directory")
        p.add_argument("--data-sha256", help="expected normalized UAV input digest")
        if mode == "inspect":
            continue
        p.add_argument("--model", choices=MODELS, required=True)
        p.add_argument(
            "--power-dbm", type=float, required=True, help="local power per site, in dBm"
        )
        p.add_argument(
            "--station",
            action="append",
            default=[],
            help="optional ordered station subset, repeat BS-01 etc.",
        )
        p.add_argument("--template", type=Path, help="required for joint or joint-city")
        if mode == "verify":
            p.add_argument("result", type=Path)
            p.add_argument("--expect-sha256", help="expected mapping digest")
        else:
            p.add_argument("--out", type=Path, required=True)


def run(args):
    pack = load_official_uav(args.path, expected_sha256=args.data_sha256)
    if args.uav_op == "radar-config":
        return _export_radar(args, pack)
    if args.uav_op == "inspect":
        return validate_official_uav(pack)
    template = load_joint(args.template) if args.template else None
    opts = dict(
        model=args.model, power_dbm=args.power_dbm, template=template, stations=args.station
    )
    if args.uav_op == "verify":
        return verify_official_uav(pack, args.result, expected_sha256=args.expect_sha256, **opts)
    if args.uav_op == "generate":
        return generate_official_uav(pack, args.out, **opts)
    if args.out.suffix.lower() != ".json":
        raise ValueError("use a .json file for the converted platform configuration")
    c = _convert(pack, **opts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(canonical(c.model_dump()) + b"\n")
    return _mapping(pack, c, args.model, template)
