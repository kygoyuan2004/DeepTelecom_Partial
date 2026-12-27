"""DeepTelecom Generate interoperability. The only input consumed is config.json."""

from __future__ import annotations

import csv
import io
import json
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .bundle import hash_file, read, runtime
from .channels import C, rt_runtime
from .city_limits import BOUNDS, MATERIALS, check_crop, match_crop
from .config import CITY_MAX_HZ, OfficialConfig, SolverConfig, capabilities, unique
from .joint_artifacts import arrays, atomic, safe_dir
from .records import EXTRAS, record, stamp
from .rt_materials import check_reference, fix_city_materials
from .scenes import asset_record, canonical, digest


def _bytes(source, member):
    path = Path(source)
    if path.is_dir():
        path = path / member
    if path.suffix.lower() == ".zip":
        if path.stat().st_size > 20_000_000:
            raise ValueError("oversize Generate ZIP")
        try:
            with ZipFile(path) as z:
                names = z.namelist()
                if len(names) > 40 or len(names) != len(set(names)) or member not in names:
                    raise ValueError(f"expected one {member} at the root of the ZIP")
                if z.getinfo(member).file_size > 4_000_000:
                    raise ValueError("oversize ZIP member")
                with z.open(member) as src:
                    raw = src.read(4_000_001)
        except BadZipFile as exc:
            raise ValueError("invalid Generate ZIP") from exc
    else:
        with path.open("rb") as src:
            raw = src.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("oversize input")
    return raw


def _json(raw):
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)


def _decode(raw):
    obj = _json(raw)
    if not isinstance(obj, dict):
        raise ValueError("expected a city configuration")
    if "base_station" in obj and "base_stations" not in obj:
        single = obj.pop("base_station")
        if not isinstance(single, dict):
            raise ValueError("expected a base station")
        if "antenna" in single and "base_station_antenna" not in obj:
            obj["base_station_antenna"] = single.pop("antenna")
        obj["base_stations"] = [{"name": "bs1", **single}]
    stations = obj.get("base_stations")
    if isinstance(stations, list) and stations and isinstance(stations[0], dict):
        if "antenna" in stations[0] and "base_station_antenna" not in obj:
            shared = stations[0].pop("antenna")
            for other in stations[1:]:
                if isinstance(other, dict) and "antenna" in other:
                    if other.pop("antenna") != shared:
                        raise ValueError(
                            "the official profile requires a common transmitter antenna"
                        )
            obj["base_station_antenna"] = shared
    for i, bs in (
        enumerate(obj.get("base_stations") or [], 1)
        if isinstance(obj.get("base_stations"), list)
        else ()
    ):
        if isinstance(bs, dict):
            bs.setdefault("name", f"bs{i}")
    c = OfficialConfig.model_validate(obj)
    c._raw = raw
    return c


def load_official(source):
    return _decode(_bytes(source, "config.json"))


def _request(config):
    if not isinstance(config, OfficialConfig):
        raise ValueError("expected an OfficialConfig")
    raw = config._raw
    fields = config.model_dump()
    if raw is None or _decode(raw).model_dump() != fields:
        raw = canonical(OfficialConfig.model_validate(fields).model_dump(exclude_none=True)) + b"\n"
    return _decode(raw)


def city_route(r):
    """Arc-length sampling. An interior corner adopts the velocity of the next segment."""
    if r.mode == "points":
        if r.positions_m is None or (r.waypoints_m, r.sample_every_s, r.speed_m_s) != (
            None,
            None,
            None,
        ):
            raise ValueError("points need positions only")
        x = np.asarray(r.positions_m)
        return x, np.zeros_like(x)
    if (
        r.positions_m is not None
        or r.waypoints_m is None
        or r.speed_m_s is None
        or r.sample_every_s is None
    ):
        raise ValueError("route needs waypoints, sample_every_s and speed_m_s")
    vertices = np.asarray(r.waypoints_m)
    if len(vertices) == 1:
        return vertices, np.zeros_like(vertices)
    delta = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.min(lengths) < 1e-8:
        raise ValueError("duplicate adjacent waypoints")
    ends = np.cumsum(lengths)
    step = r.speed_m_s * r.sample_every_s
    n = 1 + int(np.floor(ends[-1] / step + 1e-9))
    if n > 100000:
        raise ValueError("route exceeds 100000 positions")
    distances = np.minimum(ends[-1], np.arange(n) * step)
    idx = np.minimum(len(lengths) - 1, ends.searchsorted(distances, side="right"))
    unit = delta / lengths[:, None]
    position = vertices[idx] + (distances - np.r_[0.0, ends][idx])[:, None] * unit[idx]
    return position, unit[idx] * r.speed_m_s


def validate_official(config, *, device="cpu", execution=False):
    c = _request(config)
    if device not in ("cpu", "gpu"):
        raise ValueError("choose cpu or gpu")
    if execution and capabilities()["sionna_rt"] != "2.2.1":
        raise ValueError("requires deeptelecom[rt] and Sionna RT 2.2.1")
    missing = set(c.materials) - MATERIALS[c.scene.name]
    if missing:
        raise ValueError(f"unused material in {c.scene.name}: {sorted(missing)}")
    positions, velocity = city_route(c.receiver)
    bs = c.base_stations
    check_crop(c.scene.name, [b.position_m for b in bs])
    check_crop(c.scene.name, c.receiver.waypoints_m or c.receiver.positions_m)
    if any(x[2] <= 0 for x in (c.receiver.waypoints_m or c.receiver.positions_m)) or any(
        tx.position_m[2] <= 0 for tx in bs
    ):
        raise ValueError("city stations and receivers must be above the ground")
    p = c.propagation
    fc = c.radio.frequency_ghz * 1e9
    if (
        max(fc, float(np.float32(fc))) > CITY_MAX_HZ[c.scene.name]
        or c.radio.bandwidth_mhz * 1e6 >= 2 * fc
        or np.float32(c.radio.bandwidth_mhz * 1e6) <= 0
    ):
        raise ValueError("carrier or band outside allowed range for this city")
    if len(set(b.name for b in bs)) != len(bs) or any(
        b.name.startswith("rx") and b.name[2:].isdigit() for b in bs
    ):
        raise ValueError("duplicate or reserved station name")
    if not p.los and not (
        p.max_depth
        and (p.specular_reflection or p.diffuse_reflection or p.refraction or p.diffraction)
    ):
        raise ValueError("enable a propagation mechanism")
    for tx in bs:
        if tx.look_at_m is not None and (
            tx.azimuth_deg is not None or tx.position_m == tx.look_at_m
        ):
            raise ValueError("choose an unambiguous look-at point or orientation")
        if tx.azimuth_deg is None and tx.downtilt_deg:
            raise ValueError("downtilt requires an azimuth")
        if tx.look_at_m is not None and np.array_equal(
            np.asarray(tx.look_at_m, dtype=np.float32), np.asarray(tx.position_m, dtype=np.float32)
        ):
            raise ValueError("look-at point collapses at solver precision")
        dist = np.linalg.norm(positions - tx.position_m, axis=1)
        if dist.min() < C / fc:
            raise ValueError("receiver within one wavelength of a station")
    ntx, nrx = len(bs), len(positions)
    ports = c.base_station_antenna.ports * c.receiver.antenna.ports
    chunks = (nrx + 49) // 50
    rays = ntx * p.rays * chunks
    cov = c.output.coverage_map
    if (
        ntx * ports * nrx > 300000
        or rays > 80000000
        or (cov and ntx * cov.rays > 80000000)
        or ntx * p.rays * (1 + p.max_depth) > 64000000
    ):
        raise ValueError("city run exceeds the resource budget")
    return dict(
        scene=c.scene.name,
        device=device,
        positions=nrx,
        stations=ntx,
        ports_per_link=ports,
        frequency_hz=fc,
        chunks=chunks,
        path_rays=rays,
        coverage_rays=ntx * cov.rays if cov else 0,
        config_sha256=digest(c._raw),
        first_m=positions[0].tolist(),
        last_m=positions[-1].tolist(),
        max_speed_m_s=float(np.linalg.norm(velocity, axis=1).max()),
        physical_validation="unvalidated",
    )


def _array(rt, a):
    return rt.PlanarArray(
        num_rows=a.rows,
        num_cols=a.columns,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern=a.pattern,
        polarization=a.polarization,
    )


@contextmanager
def _scene(c, device):
    rt = rt_runtime(device)
    import drjit as dr

    previous = dr.thread_count()
    try:
        if device == "cpu":
            dr.set_thread_count(c.cpu_threads)
        source = getattr(rt.scene, c.scene.name)
        scene = rt.load_scene(source)
        match_crop(c.scene.name, scene)
        scene.frequency = c.radio.frequency_ghz * 1e9
        scene.bandwidth = c.radio.bandwidth_mhz * 1e6
        reference = fix_city_materials(scene, c.scene.name, c.radio.frequency_ghz * 1e9)
        changes = {}
        for name, params in c.materials.items():
            surfaces = [o for o in scene.objects.values() if o.radio_material.name == name]
            if not surfaces:
                raise ValueError(f"unused material {name}")
            replacement = rt.RadioMaterial(
                "user_" + name,
                relative_permittivity=params.relative_permittivity,
                conductivity=params.conductivity_s_m,
                scattering_coefficient=params.scattering_coefficient,
            )
            for obj in surfaces:
                obj.radio_material = replacement
            changes[name] = dict(**params.model_dump(), objects=len(surfaces))
        active = {o.radio_material.name: o.radio_material for o in scene.objects.values()}
        materials = {
            n: dict(
                relative_permittivity=float(v.relative_permittivity[0]),
                conductivity_s_m=float(v.conductivity[0]),
                scattering_coefficient=float(v.scattering_coefficient[0]),
            )
            for n, v in active.items()
        }
        scene.tx_array = _array(rt, c.base_station_antenna)
        scene.rx_array = _array(rt, c.receiver.antenna)
        for tx in c.base_stations:
            orientation = np.deg2rad([tx.azimuth_deg or 0, tx.downtilt_deg, 0]).tolist()
            node = rt.Transmitter(
                name=tx.name,
                position=tx.position_m,
                power_dbm=tx.power_dbm,
                orientation=orientation,
            )
            scene.add(node)
            if tx.look_at_m is not None:
                node.look_at(tx.look_at_m)
        info = dict(
            name=c.scene.name, source="sionna-rt==2.2.1", xml_sha256=hash_file(Path(source))
        )
        yield (
            rt,
            scene,
            dict(
                scene=info,
                materials=materials,
                materials_changed=changes,
                material_reference=reference,
            ),
        )
    finally:
        if device == "cpu":
            dr.set_thread_count(previous)


def _chunk(paths, n, t):
    h, tau = paths.cir(normalize_delays=False, out_type="numpy")
    a = h[..., 0]
    shape = (n, t, a.shape[-1])
    kind = np.asarray(paths.interactions)
    interactions = (len(kind), *shape)
    return dict(
        a=a.astype(np.complex64),
        tau_s=tau.astype(np.float32).reshape(shape),
        valid=np.asarray(paths.valid, dtype=bool).reshape(shape).copy(),
        doppler_hz=np.asarray(paths.doppler, dtype=np.float32).reshape(shape).copy(),
        **{
            f"{key}_rad": np.asarray(getattr(paths, key), dtype=np.float32).reshape(shape).copy()
            for key in ("theta_t", "phi_t", "theta_r", "phi_r")
        },
        interaction=kind.reshape(interactions).copy(),
        vertices_m=np.asarray(paths.vertices, dtype=np.float32).reshape(*interactions, 3).copy(),
    )


def _combine(parts):
    longest = max(d["a"].shape[-1] for d in parts)
    rows = sum(len(d["a"]) for d in parts)
    result = {}
    total = 0
    for name, v in parts[0].items():
        rx = int(name in ("vertices_m", "interaction"))
        path = -2 if name == "vertices_m" else -1
        shape = list(v.shape)
        shape[rx] = rows
        shape[path] = longest
        total += int(np.prod(shape)) * v.dtype.itemsize
        if total > 900 * 1024**2:
            raise ValueError("city data exceeds 900 MiB after padding")
        result[name] = np.full(shape, -1 if name == "tau_s" else 0, dtype=v.dtype)
        start = 0
        for d in parts:
            item = d[name]
            stop = start + item.shape[rx]
            where = [slice(None)] * len(shape)
            where[rx] = slice(start, stop)
            where[path] = slice(item.shape[path])
            result[name][tuple(where)] = item
            start = stop
    return result


def _metrics(a, tx_dbm):
    watts = (abs(a) ** 2).sum((1, 3, 4)) / (a.shape[1] * a.shape[3])
    gain = 10 * np.log10(watts + 1e-30)
    power = gain + tx_dbm[None, :]
    visible = gain > -299
    return dict(
        path_gain_db=gain.astype(np.float32),
        best_station=gain.argmax(1),
        received_power_dbm=power,
        linked=visible,
        best_gain_tx=np.where(visible.any(1), gain.argmax(1), -1),
        best_power_tx=np.where(visible.any(1), np.where(visible, power, -np.inf).argmax(1), -1),
    )


def _simulate(c, device):
    pos, vel = city_route(c.receiver)
    p = c.propagation
    flags = p.model_dump(exclude={"rays"})
    parts = []
    cov = c.output.coverage_map
    result = {}
    with _scene(c, device) as (rt, scene, info):
        solver = rt.PathSolver()
        for start in range(0, len(pos), 50):
            indexes = range(start, min(start + 50, len(pos)))
            for i in indexes:
                scene.add(rt.Receiver(f"rx{i}", pos[i].tolist(), velocity=vel[i].tolist()))
            paths = solver(
                scene,
                samples_per_src=p.rays,
                max_num_paths_per_src=8 * p.rays,
                synthetic_array=True,
                seed=c.seed,
                **flags,
            )
            parts.append(_chunk(paths, len(indexes), len(c.base_stations)))
            for i in indexes:
                scene.remove(f"rx{i}")
            del paths
            if sum(v.nbytes for part in parts for v in part.values()) > 900 * 1024**2:
                raise ValueError("oversized city data")
        channels = _combine(parts)
        result["paths.npz"] = {key: channels.pop(key) for key in ("vertices_m", "interaction")}
        channels.update(
            position_m=pos,
            velocity_m_s=vel,
            station_position_m=np.asarray([b.position_m for b in c.base_stations]),
            **_metrics(channels["a"], np.asarray([b.power_dbm for b in c.base_stations])),
        )
        result["channels.npz"] = channels
        if cov:
            mapping = rt.RadioMapSolver()(
                scene, cell_size=[cov.cell_m] * 2, samples_per_tx=cov.rays, seed=42, **flags
            )
            result["coverage.npz"] = dict(
                path_gain=np.array(mapping.path_gain), cell_centers_m=np.array(mapping.cell_centers)
            )
    return result, info


HEADER = (
    "receiver",
    "x_m",
    "y_m",
    "z_m",
    "base_station",
    "path_gain_db",
    "received_power_dbm",
    "best_station",
)


def _summary(c, d):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    for i, x in enumerate(d["position_m"]):
        for t, tx in enumerate(c.base_stations):
            fields = ["", ""]
            if d["linked"][i, t]:
                fields = [
                    f"{float(d[key][i, t]):.2f}" for key in ("path_gain_db", "received_power_dbm")
                ]
            writer.writerow(
                [
                    i + 1,
                    *(f"{value:.2f}" for value in x),
                    tx.name,
                    *fields,
                    "yes" if d["best_gain_tx"][i] == t else "",
                ]
            )
    return stream.getvalue().encode("utf8")


def _unit_direction(d, key, shape, valid):
    theta = d[f"theta_{key}_rad"]
    phi = d[f"phi_{key}_rad"]
    if any(v.shape != shape or v.dtype != np.float32 or np.any(v[~valid]) for v in (theta, phi)):
        raise ValueError("invalid path angles")
    if (
        np.any(theta < 0)
        or np.any(theta > np.float32(np.pi))
        or np.any(abs(phi) > np.float32(np.pi))
    ):
        raise ValueError("invalid path angle range")
    theta, phi = theta.astype(float), phi.astype(float)
    return np.stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1
    )


def _verify_arrays(c, r):
    d = r["channels.npz"]
    path = r["paths.npz"]
    pos, vel = city_route(c.receiver)
    stations = np.asarray([b.position_m for b in c.base_stations])
    a = d["a"]
    if (
        a.ndim != 5
        or a.shape[:4]
        != (len(pos), c.receiver.antenna.ports, len(stations), c.base_station_antenna.ports)
        or a.dtype != np.complex64
    ):
        raise ValueError("unexpected city channel dimensions")
    shape = a.shape[::2]
    for k, correct in [
        ("station_position_m", stations),
        ("position_m", pos),
        ("velocity_m_s", vel),
        *_metrics(a, np.asarray([b.power_dbm for b in c.base_stations])).items(),
    ]:
        if d[k].dtype != correct.dtype or not np.array_equal(d[k], correct):
            raise ValueError(f"city {k} disagrees with configuration or CIR")
    if (
        any(d[k].shape != shape for k in ("tau_s", "doppler_hz", "valid"))
        or d["valid"].dtype != bool
    ):
        raise ValueError("inconsistent path axes")
    valid = d["valid"]
    tau = d["tau_s"]
    kind = path["interaction"]
    xyz = path["vertices_m"]
    if (
        kind.ndim != 4
        or kind.shape[1:] != shape
        or xyz.shape != (*kind.shape, 3)
        or kind.dtype.kind not in "iu"
        or xyz.dtype != np.float32
        or tau.dtype != np.float32
        or d["doppler_hz"].dtype != np.float32
        or np.any(kind[:, ~valid])
        or np.any(xyz[:, ~valid])
        or np.any(d["doppler_hz"][~valid])
        or np.any((kind[1:] != 0) & (kind[:-1] == 0))
        or len(kind) > c.propagation.max_depth
        or np.any(tau[valid] < 0)
        or np.any(tau[~valid] != -1)
        or np.any(np.where(valid[:, None, :, None, :], 0, a) != 0)
    ):
        raise ValueError("inconsistent city path padding")
    p = c.propagation
    allowed = [0] + [
        v
        for v, on in (
            (1, p.specular_reflection),
            (2, p.diffuse_reflection),
            (4, p.refraction),
            (8, p.diffraction),
        )
        if on
    ]
    if not np.isin(kind, allowed).all() or (not p.los and np.any(valid & ~kind.any(0))):
        raise ValueError("path not enabled in configuration")
    # Independent path length check including every active interaction.
    prior = stations[None, :, None, :]
    lengths = np.zeros(shape)
    terminal = np.zeros(shape, dtype=kind.dtype)
    for codes, x in zip(kind, xyz, strict=True):
        terminal = np.where(codes != 0, codes, terminal)
        target = np.where((codes != 0)[..., None], x, prior)
        lengths += np.linalg.norm(target - prior, axis=-1)
        prior = target
    final = prior - pos[:, None, None, :]
    last = np.linalg.norm(final, axis=-1)
    lengths += last
    last = np.broadcast_to(last, shape)
    error = np.max(abs(lengths[valid] - tau[valid].astype(float) * C), initial=0.0)
    if error > 0.01:
        raise ValueError(f"delay inconsistent with bounce points by {error} m")
    if np.any(last[valid] <= 0):
        raise ValueError("zero-length last segment")
    carrier = c.radio.frequency_ghz * 1e9
    velocity = np.broadcast_to(vel[:, None, None, :], final.shape)
    projected = np.divide((velocity * final).sum(-1), last, out=np.zeros_like(last), where=last > 0)
    shift = np.broadcast_to(projected * carrier / C, shape)
    diff = abs(shift - d["doppler_hz"])
    # Sionna stores float32 directions and vertices separately. Bound endpoint roundoff
    # by path length over final segment, with a cap of 1 milliradian.
    angle = np.clip(64 * np.finfo(np.float32).eps * lengths / np.maximum(last, 1e-9), 0.0001, 0.001)
    guard = 1e-5 + angle * np.linalg.norm(vel, axis=1)[:, None, None] * carrier / C
    diffuse = valid & (terminal == 2)
    regular = valid & ~diffuse
    if np.any(diff[regular] > guard[regular]):
        raise ValueError("Doppler disagrees with endpoint velocity and arrival direction")
    # The velocity projection uses Sionna's stored arrival direction. Check it
    # independently, even on paths for which the terminal is a diffuse scatterer.
    vector, departure = (_unit_direction(d, key, shape, valid) for key in ("r", "t"))
    speed = np.linalg.norm(vel, axis=1)[:, None, None]
    projection = (velocity * vector).sum(-1) * carrier / C
    residual = abs(projection - d["doppler_hz"])
    angular_precision = 32 * np.finfo(np.float32).eps
    if np.any((residual > 1e-5 + angular_precision * speed * carrier / C) & valid):
        raise ValueError("Doppler disagrees with solver angles and endpoint velocity")
    # For a final diffuse hit, RT 2.2.1 uses SurfaceInteraction.spawn_ray_to.
    # Mitsuba 3.9.1 shifts the origin along the surface normal by
    # (1+max(abs(p))) * RayEpsilon. The original hit must be within this
    # distance of the arrival ray. Delays still use the original vertices.
    ray_epsilon = 1500 * 2.0 ** (-24)
    offset = np.where(diffuse, (1 + np.max(abs(prior), axis=-1)) * ray_epsilon, 0.0)
    # A diffraction target instead uses the RT image-method wedge displacement
    # (1 mm) followed by its offset_p with EPSILON_FLOAT=100 * 2^-24.
    diffraction = valid & (terminal == 8)
    offset = np.where(
        diffraction, 1e-3 + (1.001 + np.max(abs(prior), axis=-1)) * 100 * 2.0 ** (-24), offset
    )
    miss = np.linalg.norm(np.cross(final, vector), axis=-1)
    tolerance = np.where(diffuse | diffraction, angular_precision, angle) * last
    if np.any(((miss > offset + tolerance) | ((final * vector).sum(-1) <= 0)) & valid):
        raise ValueError("arrival direction misses the final interaction")
    start = pos[:, None, None, :] - stations[None, :, None, :]
    first = (
        np.where((kind[0] != 0)[..., None], xyz[0] - stations[None, :, None, :], start)
        if len(kind)
        else start
    )
    first_length = np.linalg.norm(first, axis=-1)
    if np.any(
        (
            ((first * departure).sum(-1) <= 0)
            | (np.linalg.norm(np.cross(first, departure), axis=-1) > 0.001 * first_length)
        )
        & valid
    ):
        raise ValueError("departure direction misses the first interaction")
    if c.output.coverage_map:
        m = r["coverage.npz"]
        g, x = m["path_gain"], m["cell_centers_m"]
        if (
            g.ndim != 3
            or g.shape[0] != len(stations)
            or x.shape != (*g.shape[1:], 3)
            or np.any(g < 0)
        ):
            raise ValueError("invalid radio map")
        # RT 2.2.1 expands the bounding box to whole cells about its centre.
        cell = np.float32(c.output.coverage_map.cell_m)
        bounds = np.asarray(BOUNDS[c.scene.name], np.float32)
        nx, ny = np.ceil((bounds[1] - bounds[0]) / cell).astype(int)
        center = bounds.mean(axis=0)
        if g.dtype != np.float32 or x.dtype != np.float32 or g.shape[1:] != (ny, nx):
            raise ValueError("unexpected radio map dimensions or precision")
        for axis, size in enumerate((nx, ny)):
            expected = center[axis] + (np.arange(size) - (size - 1) / 2) * float(cell)
            if not np.allclose(
                x[..., axis], expected if axis == 0 else expected[:, None], atol=0.001, rtol=0
            ):
                raise ValueError("unexpected radio map origin, orientation or spacing")
        if not np.allclose(x[..., 2], 1.5, atol=0.001, rtol=0):
            raise ValueError("unexpected radio map height")
    if not all(np.isfinite(x).all() for group in r.values() for x in group.values()):
        raise ValueError("nonfinite city result")
    return dict(
        valid_paths=int(valid.sum()),
        positions=len(pos),
        channels_shape=list(a.shape),
        no_link_positions=int((d["best_gain_tx"] < 0).sum()),
        different_power_choice=int(np.count_nonzero(d["best_gain_tx"] != d["best_power_tx"])),
        max_length_error_m=float(error),
        max_doppler_error_hz=float(np.max(diff[valid], initial=0.0)),
        max_angle_doppler_error_hz=float(np.max(residual[valid], initial=0.0)),
        terminal_diffuse=int(diffuse.sum()),
        terminal_diffraction=int(diffraction.sum()),
        diffraction_offset_bound_m=float(np.max(offset[diffraction], initial=0.0)),
        diffraction_arrival_miss_m=float(np.max(miss[diffraction], initial=0.0)),
        diffuse_shadow_offset_bound_m=float(np.max(offset[diffuse], initial=0.0)),
        diffuse_arrival_miss_m=float(np.max(miss[diffuse], initial=0.0)),
        physical_validation="unvalidated",
    )


def generate_official(config, out, *, device="cpu"):
    """Run the official city configuration in the selected, explicit device context."""
    from types import SimpleNamespace

    from .config import SceneSpec

    start = time.perf_counter()
    c = _request(config)
    path = Path(out)
    if path.exists():
        raise FileExistsError(path)
    preflight = validate_official(c, device=device, execution=True)
    outputs, info = _simulate(c, device)
    report = _verify_arrays(c, outputs)
    env = runtime(SimpleNamespace(solver=SolverConfig(backend="sionna", device=device)))
    path.mkdir(parents=True)
    atomic(path / "config.json", lambda f: f.write(c._raw))
    for name, data in outputs.items():
        arrays(path / name, data)
    atomic(path / "summary.csv", lambda f: f.write(_summary(c, outputs["channels.npz"])))
    files = {name: hash_file(path / name) for name in [*outputs, "summary.csv"]}
    metadata = dict(
        schema_id="deeptelecom-official-city-result-v1",
        data_type="synthetic",
        config=_json(c._raw),
        config_sha256=digest(c._raw),
        base_stations=[b.name for b in c.base_stations],
        runtime=env,
        versions=env["dependencies"],
        generator_sha256=env["source_sha256"],
        **info,
        assets=asset_record(SceneSpec(id=c.scene.name)),
        **stamp(start),
        preflight=preflight,
        report=report,
        files_sha256=files,
    )
    record(path, c, metadata, outputs, joint=False)
    return {
        **report,
        "run_id": metadata["run_id"],
        "metadata_sha256": hash_file(path / "metadata.json"),
    }


_SPECS = {
    "channels.npz": {
        "a",
        "tau_s",
        "valid",
        "doppler_hz",
        "theta_r_rad",
        "phi_r_rad",
        "theta_t_rad",
        "phi_t_rad",
        "position_m",
        "velocity_m_s",
        "station_position_m",
        "path_gain_db",
        "received_power_dbm",
        "linked",
        "best_station",
        "best_gain_tx",
        "best_power_tx",
    },
    "paths.npz": {"vertices_m", "interaction"},
    "coverage.npz": {"path_gain", "cell_centers_m"},
}


def _report_matches(config, reference, observed):
    # libm can differ by a few units in the last place between OSes. Apply
    # arithmetic roundoff bounds only to the residual diagnostics. All path,
    # Doppler, power, CSV and checksum checks have already run independently.
    if not isinstance(reference, dict) or reference.keys() != observed.keys():
        return False
    speed = config.receiver.speed_m_s or 0.0
    scales = {
        "max_angle_doppler_error_hz": speed * config.radio.frequency_ghz * 1e9 / C,
        "max_doppler_error_hz": speed * config.radio.frequency_ghz * 1e9 / C,
        "max_length_error_m": 2000.0,
        "diffraction_arrival_miss_m": 2000.0,
        "diffuse_arrival_miss_m": 2000.0,
    }
    for key, v in observed.items():
        stored = reference[key]
        if type(stored) is not type(v):
            return False
        if key in scales:
            if (
                not np.isfinite(stored)
                or stored < 0
                or abs(stored - v) > 16 * np.finfo(float).eps * max(1.0, scales[key])
            ):
                return False
        elif stored != v:
            return False
    return True


def _load(path, expected_sha256):
    path = Path(path)
    if expected_sha256 is not None and hash_file(path / "metadata.json") != expected_sha256:
        raise ValueError("unexpected city receipt")
    c = load_official(path)
    names = set(_SPECS)
    if not c.output.coverage_map:
        names.remove("coverage.npz")
    safe_dir(path, EXTRAS | names | {"config.json", "summary.csv", "metadata.json"}, complete=True)
    meta = read(path / "metadata.json")
    deps = meta["runtime"]["dependencies"]
    if (
        meta["schema_id"] != "deeptelecom-official-city-result-v1"
        or meta["data_type"] != "synthetic"
        or meta["config_sha256"] != digest(c._raw)
        or canonical(meta["config"]) != canonical(_json(c._raw))
        or meta["preflight"] != validate_official(c, device=meta["preflight"]["device"])
        or meta["runtime"]["device"] != {"cpu": "cpu", "gpu": "cuda"}[meta["preflight"]["device"]]
        or meta["assets"]["id"] != c.scene.name
        or meta["scene"]["name"] != c.scene.name
        or meta["scene"]["source"] != "sionna-rt==2.2.1"
        or meta["versions"] != deps
        or deps["sionna-rt"] != "2.2.1"
        or meta["generator_sha256"] != meta["runtime"]["source_sha256"]
        or meta["base_stations"] != [b.name for b in c.base_stations]
        or set(meta["materials_changed"]) != set(c.materials)
        or set(meta["materials"])
        != {("user_" + name if name in c.materials else name) for name in MATERIALS[c.scene.name]}
        or meta["files_sha256"] != {f: hash_file(path / f) for f in names | {"summary.csv"}}
    ):
        raise ValueError("invalid city metadata or changed artifact")
    if "material_reference" in meta:
        check_reference(
            c.scene.name,
            c.radio.frequency_ghz * 1e9,
            meta["material_reference"],
            effective=meta["materials"],
            overrides=c.materials,
        )
    for mat, v in c.materials.items():
        row = meta["materials_changed"][mat]
        if row["objects"] < 1 or any(
            row[k] != value or not np.isclose(meta["materials"]["user_" + mat][k], value)
            for k, value in v.model_dump().items()
        ):
            raise ValueError("invalid city material")
    result = {}
    for name in names:
        with ZipFile(path / name) as z:
            if (
                sorted(z.namelist()) != sorted(k + ".npy" for k in _SPECS[name])
                or sum(e.file_size for e in z.infolist()) > 1024**3
            ):
                raise ValueError("invalid city array members")
        with np.load(path / name, allow_pickle=False) as f:
            result[name] = {k: f[k] for k in f}
    report = _verify_arrays(c, result)
    if (path / "summary.csv").read_bytes() != _summary(
        c, result["channels.npz"]
    ) or not _report_matches(c, meta["report"], report):
        raise ValueError("inconsistent city summary")
    report = meta["report"]
    del meta["run_manifest_sha256"]
    record(path, c, meta, result, joint=False, verify=True)
    return (
        c,
        result,
        dict(**report, run_id=meta["run_id"], metadata_sha256=hash_file(path / "metadata.json")),
    )


def verify_official(out, *, expected_sha256=None):
    return _load(out, expected_sha256)[2]


def load_official_data(out, *, expected_sha256=None):
    return _load(out, expected_sha256)[1]


# Pin both input and results. Local generators are identified by their own code digest.
REFERENCE_SHA256 = "c521845bc29271ed71e2fa45c010140487c7a4676129fdeeb9a178f4a458b483"


def compare_official(out, reference, *, expected_sha256=None):
    c, r, report = _load(out, expected_sha256)
    d = r["channels.npz"]
    src = _bytes(reference, "reference.json")
    if digest(src) != REFERENCE_SHA256:
        raise ValueError("use the published DeepTelecom reference.json without edits")
    ref = _json(src)
    if ref["config_sha256"] != digest(c._raw):
        raise ValueError("input does not match the published reference config")
    positions = np.asarray(ref["positions_m"])
    gain = np.asarray(ref["path_gain_db"], dtype=float)
    delay = np.asarray(ref["strongest_path_delay_ns"], dtype=float)
    if positions.shape != d["position_m"].shape or gain.shape != d["path_gain_db"].shape:
        raise ValueError("incompatible positions or station count")
    limits = ref["tolerance"]
    both = np.isfinite(gain) & d["linked"]
    powers = (abs(d["a"]) ** 2).sum(axis=(1, 3))
    reached = bool(np.array_equal(np.isfinite(gain), d["linked"]))
    est = (
        np.take_along_axis(d["tau_s"], powers.argmax(-1)[..., None], axis=-1)[..., 0] * 1e9
        if powers.shape[-1]
        else np.zeros_like(gain)
    )
    max_gain = float(np.max(abs(gain[both] - d["path_gain_db"][both]), initial=0))
    max_delay = float(np.max(abs(delay[both] - est[both]), initial=0))
    ratio = abs(report["valid_paths"] - ref["valid_paths"]) / ref["valid_paths"]
    error = float(np.max(abs(positions - d["position_m"])))
    passed = (
        error <= 0.001
        and reached
        and max_gain <= limits["path_gain_db"]
        and max_delay <= limits["strongest_path_delay_ns"]
        and ratio <= limits["valid_paths_relative"]
    )
    return dict(
        **report,
        reference_sha256=digest(src),
        config_sha256=digest(c._raw),
        compared_links=int(both.sum()),
        same_links=reached,
        max_coordinate_error_m=error,
        max_gain_error_db=max_gain,
        max_strongest_delay_error_ns=max_delay,
        path_count_relative_error=ratio,
        reference_paths=ref["valid_paths"],
        pass_tolerance=passed,
    )
