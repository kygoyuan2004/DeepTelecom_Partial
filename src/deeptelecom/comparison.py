"""Compare verified simulation runs with fixed, declared numerical acceptance rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from re import fullmatch

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .api import _kind, load_data
from .bundle import hash_file, read
from .scenes import canonical, digest

_PINS = {
    "radar": "radar.json",
    "signal": "signal.json",
    "official": "metadata.json",
    "joint": "joint.json",
    "bundle": "run_manifest.json",
}


@dataclass(frozen=True)
class _Limits:
    delay_ns: float
    power_db: float
    doppler_hz: float
    vertex_m: float
    direction: float
    complex_rtol: float
    complex_atol: float = 1e-14


_SAME = _Limits(0.001, 0.0001, 0.001, 0.0001, 0.00001, 2e-6)
_CROSS = _Limits(0.01, 0.01, 0.01, 0.003, 0.001, 0.01)


def _require_equal(key, a, b):
    """Report a compact breadcrumb even for large trajectories and material tables."""
    if type(a) is type(b):
        if isinstance(a, dict):
            for field in sorted(a.keys() | b.keys()):
                if field not in a or field not in b:
                    raise ValueError(f"incompatible {key}.{field}: missing field")
                _require_equal(f"{key}.{field}", a[field], b[field])
            return
        if isinstance(a, list):
            _require_equal(key + ".length", len(a), len(b))
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                _require_equal(f"{key}[{i}]", x, y)
            return
        if a == b:
            return
    raise ValueError(f"incompatible {key}: {repr(a)[:100]} vs {repr(b)[:100]}")


def _without_device(d, *keys):
    """Drop only concrete device selectors at known schema locations."""
    d = dict(d)
    if not keys:
        d.pop("device", None)
    elif isinstance(d.get(keys[0]), dict):
        d[keys[0]] = _without_device(d[keys[0]], *keys[1:])
    return d


def _semantics(root, kind, manifest, config):
    env = manifest["environment"]
    deps = dict(env["dependencies"])
    deps["python"] = ".".join(deps["python"].split(".")[:2])
    solver = _without_device(manifest["solver"])
    if kind == "joint":
        config = _without_device(_without_device(config, "rt"), "link", "solver")
        solver = _without_device(_without_device(solver, "link"), "environment")
    if kind == "signal":
        config = _without_device(config, "channel", "solver")
        solver = _without_device(solver, "environment")
    if kind == "radar":
        config = _without_device(config, "rt")
        solver = _without_device(solver, "environment")
    if kind == "bundle":
        config = _without_device(config, "solver")
    settings = {
        k: manifest[k]
        for k in (
            "schema_id",
            "physical_validation",
            "uses",
            "solver_version",
            "tolerance",
            "seed",
            "scene",
            "propagation",
            "weather",
        )
    }
    if kind != "bundle":
        index = read(root / "data/index.json")
        for group in index["files"].values():
            for field in group.values():
                # Ray and bounce capacities are padding, not a physical observable.
                for i, axis in enumerate(field["axes"]):
                    if axis in ("ray", "bounce"):
                        field["shape"][i] = None
        settings["index"] = index
    if kind == "official":
        meta = read(root / "metadata.json")
        settings["official"] = {
            k: meta[k]
            for k in (
                "assets",
                "scene",
                "materials",
                "materials_changed",
                "base_stations",
                "schema_id",
                "data_type",
            )
        }
        if "material_reference" in meta:
            settings["official"]["material_reference"] = meta["material_reference"]
    elif kind in ("joint", "radar", "signal"):
        settings["axes"] = read(root / _PINS[kind])["axes"]
    else:
        meta = read(root / "metadata.json")
        if "object_map" in meta:
            # Require an identical mesh/material catalogue, regardless of
            # runtime shape allocation order. Keep the raw ID map on disk.
            from .rt_materials import object_inventory

            settings["objects"] = object_inventory(meta.pop("object_map"))
        settings["fields"] = {
            k: v for k, v in meta.items() if k not in ("preview", "resolved_config", "tensors")
        }
    return config, dict(settings, dependencies=deps, solver=solver)


@dataclass
class _Run:
    root: Path
    pin: str
    manifest: dict
    config: dict
    settings: dict
    data: dict
    archives: dict

    @property
    def environment(self):
        return self.manifest["environment"]

    def describe(self):
        return dict(
            run_id=self.manifest["run_id"],
            sha256=self.pin,
            input_sha256=self.manifest["input_sha256"],
            resolved_sha256=self.manifest["resolved_sha256"],
            source_sha256=self.environment["source_sha256"],
            device=self.environment["device"],
            dependencies=self.environment["dependencies"],
            os=self.environment["os"],
            hardware=self.environment["hardware"],
            solver=self.manifest["solver"],
        )


def _load(root, kind, expected):
    target = root / _PINS[kind]
    pin = hash_file(target) if expected is None else expected
    # load_data runs the native verify_run checks in the same pass that reads the arrays.
    data = load_data(root, expected_sha256=pin)
    manifest = read(root / "run_manifest.json")
    config = read(root / "resolved_config.json")
    env = manifest["environment"]
    if not fullmatch("[0-9a-f]{64}", str(env.get("source_sha256"))):
        raise ValueError("missing source digest")
    if env["device"] not in ("cpu", "cuda"):
        raise ValueError("unknown execution device")
    if manifest["solver"].get("backend") not in (None, "ris", "point", "sionna"):
        raise ValueError("unsupported bundle solver")
    config, settings = _semantics(root, kind, manifest, config)
    archives = {k: v["sha256"] for k, v in manifest["outputs"].items() if k.endswith(".npz")}
    if hash_file(target) != pin:
        raise ValueError("run receipt changed during comparison")
    return _Run(root, pin, manifest, config, settings, data, archives)


def _same_bytes(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)
    )


def _bound(name, dtype, kind, cross):
    if (
        dtype.kind in "bui"
        or name.endswith(("_m", "_m_s", "time_s", "_ypr_rad"))
        or name
        in {
            "panel_normal",
            "frequency_hz",
            "carrier_hz",
            "offsets_hz",
            "stft_frequency_hz",
            "stft_available_s",
        }
        or (name == "power_dbm" and kind == "joint")
    ):
        return 0.0, 0.0
    if kind == "official" or cross:
        rule = _CROSS if cross else _SAME
        if name.endswith(("_db", "_dbm")):
            return 0.0, rule.power_db
        if name.endswith(("tau_s", "round_trip_s")):
            return 0.0, rule.delay_ns * 1e-9
        if name.endswith(("doppler_hz", "doppler")):
            return 0.0, rule.doppler_hz
        if dtype.kind == "c" or name == "path_gain":
            return rule.complex_rtol, rule.complex_atol
    return (2e-10, 1e-15) if kind in ("joint", "radar") else (2e-6, 1e-14)


def _field(name, a, b, kind, cross):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise ValueError(f"incompatible tensor {name}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
    rtol, atol = _bound(name, a.dtype, kind, cross)
    exact = _same_bytes(a, b)
    failed = nonfinite = 0
    peak, worst = 0.0, None
    if a.dtype.kind in "bui":
        failed = int(np.count_nonzero(a != b))
        peak = None
        if failed:
            worst = int(np.argmax(a != b))
    elif a.dtype.kind in "fc":
        # Explicit infinity masks allow legitimate no-link -inf, never NaN.
        for start in range(0, a.size, 262144):
            end = start + 262144
            dtype = np.complex128 if a.dtype.kind == "c" else np.float64
            x = a.flat[start:end].astype(dtype, copy=False)
            y = b.flat[start:end].astype(dtype, copy=False)
            valid = np.isfinite(x) & np.isfinite(y)
            nonfinite += int(np.count_nonzero(~valid & (x != y)))
            delta = abs(x[valid] - y[valid])
            block_peak = float(delta.max(initial=0))
            if block_peak > peak:
                peak = block_peak
                worst = start + int(np.flatnonzero(valid)[np.argmax(delta)])
            if worst is None and nonfinite:
                worst = start + int(np.argmax(~valid & (x != y)))
            failed += int(np.count_nonzero(delta > atol + rtol * abs(x[valid])))
    else:
        raise ValueError(f"unsupported tensor dtype for {name}")
    index = None if worst is None else [int(i) for i in np.unravel_index(worst, a.shape)]
    return dict(
        passed=failed + nonfinite == 0,
        tensor_bytes_equal=exact,
        max_abs_error=peak,
        max_error_index=index,
        mismatches=failed + nonfinite,
        nonfinite_mismatches=nonfinite,
        rtol=rtol,
        atol=atol,
    )


_OFFICIAL_PATH = set(
    "a tau_s valid doppler_hz theta_r_rad phi_r_rad theta_t_rad phi_t_rad interaction vertices_m".split()
)
_RT_PATH = set(
    "a_raw cir tau_s valid doppler theta_r phi_r theta_t phi_t interactions objects vertices relative_tau_s weather_loss_db lengths_m elevations_deg pdp".split()
)


def _link(d, rx, tx, official):
    """Select only physical taps. Omit padding from interaction and object signatures."""
    p = np.flatnonzero(d["valid"][rx, tx])

    def ports(field):
        a = d[field]
        return (
            np.moveaxis(a[rx, :, tx], -1, 0)[p]
            .reshape(len(p), a.shape[1] * a.shape[3])
            .astype(complex)
        )

    def angle(name):
        return d[name + ("_rad" if official else "")][rx, tx, p].astype(float)

    def direction(side):
        theta, phi = angle("theta_" + side), angle("phi_" + side)
        return np.column_stack(
            (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
        )

    codes = d["interaction" if official else "interactions"][:, rx, tx].T[p]
    vertices = d["vertices_m" if official else "vertices"][:, rx, tx].swapaxes(0, 1)[p]
    objects = None if official else d["objects"][:, rx, tx].T[p]
    groups = {}
    object_ids = []
    for i, row in enumerate(codes):
        keep = row != 0
        signature = tuple(row[keep])
        object_ids.append(() if official else tuple(objects[i, keep]))
        groups.setdefault(signature, []).append(i)
    return dict(
        groups=groups,
        object_ids=object_ids,
        tau=d["tau_s"][rx, tx, p].astype(float),
        doppler=d["doppler_hz" if official else "doppler"][rx, tx, p].astype(float),
        vertices=vertices.astype(float),
        departure=direction("t"),
        arrival=direction("r"),
        taps=ports("a" if official else "cir"),
        raw=None if official else ports("a_raw"),
        paths=p,
    )


def _match(x, y, rule):
    # Minimize the number of out-of-tolerance pairs first. Among equally good
    # assignments minimize squared complex error, including repeated geometries.
    left, right, rejected = [], [], 0
    maxima = dict(delay_ns=0.0, doppler_hz=0.0, vertex_m=0.0, direction=0.0)
    matched_maxima = maxima.copy()
    for key in sorted(x["groups"].keys() & y["groups"].keys()):
        i, j = np.asarray(x["groups"][key]), np.asarray(y["groups"][key])
        depth = len(key)
        # Exact permutations of a long diffuse cluster need no quadratic table.
        if len(i) * len(j) > 4_194_304 and len(i) == len(j):

            def order(link, indices, depth=depth):
                def signature(n):
                    fields = ("tau", "doppler", "departure", "arrival", "taps")
                    return (
                        link["object_ids"][n],
                        link["vertices"][n, :depth].tobytes(),
                        *(link[k][n].tobytes() for k in fields),
                    )

                return np.asarray(sorted(indices, key=signature))

            i, j = order(x, i), order(y, j)
        if (
            len(i) == len(j)
            and all(
                np.array_equal(x[k][i], y[k][j])
                for k in ("tau", "doppler", "departure", "arrival", "taps")
            )
            and np.array_equal(x["vertices"][i, :depth], y["vertices"][j, :depth])
            and all(x["object_ids"][p] == y["object_ids"][q] for p, q in zip(i, j, strict=True))
        ):
            left.extend(i)
            right.extend(j)
            continue
        if len(i) * len(j) > 4_194_304:
            raise ValueError("path matching exceeds pair budget for one interaction history")
        distance = {
            "delay_ns": abs(x["tau"][i, None] - y["tau"][j]) * 1e9,
            "doppler_hz": abs(x["doppler"][i, None] - y["doppler"][j]),
            "direction": np.maximum(
                cdist(x["departure"][i], y["departure"][j]), cdist(x["arrival"][i], y["arrival"][j])
            ),
            "vertex_m": np.zeros((len(i), len(j))),
        }
        for k in range(depth):
            v = cdist(x["vertices"][i, k], y["vertices"][j, k])
            np.maximum(v, distance["vertex_m"], out=distance["vertex_m"])
        score = np.maximum.reduce([delta / getattr(rule, name) for name, delta in distance.items()])
        u = np.ascontiguousarray(x["taps"][i]).view(float)
        v = np.ascontiguousarray(y["taps"][j]).view(float)
        loss = cdist(u, v, "sqeuclidean") / max(float(np.sum(u * u) + np.sum(v * v)), 1e-40)
        # Any assignment's normalized aggregate loss <=2 by the triangle inequality.
        cost = loss + (score > 1) * (4 * (min(len(i), len(j)) + 1)) + np.minimum(score, 1) * 1e-14
        if x["raw"] is not None and depth:
            # Keep render object IDs as an exact, separate check after geometric
            # matching. Distinct renderers may enumerate the same surface differently.
            a_ids = np.asarray([x["object_ids"][p] for p in i])
            b_ids = np.asarray([y["object_ids"][q] for q in j])
            cost += (cdist(a_ids, b_ids, "hamming") != 0) * 4
        ii, jj = linear_sum_assignment(cost)
        compatible = score[ii, jj] <= 1
        left.extend(i[ii[compatible]])
        right.extend(j[jj[compatible]])
        rejected += int(np.count_nonzero(~compatible))
        for name, delta in distance.items():
            proposed = delta[ii, jj]
            maxima[name] = max(maxima[name], float(np.max(proposed)))
            matched_maxima[name] = max(
                matched_maxima[name], float(proposed[compatible].max(initial=0))
            )
    return (
        np.asarray(left, dtype=int),
        np.asarray(right, dtype=int),
        rejected,
        maxima,
        matched_maxima,
    )


def _complex_error(a, b, rule):
    delta = float(np.linalg.norm((a - b).ravel()))
    reference = float(np.linalg.norm(a.ravel()))
    bound = rule.complex_atol + rule.complex_rtol * reference
    return dict(
        l2=delta,
        relative_l2=delta / (reference + rule.complex_atol / rule.complex_rtol),
        limit_ratio=delta / bound,
    )


def _response(link, offsets):
    # The carrier phase is already in the taps. Include every path, even when
    # another solver lost that path, in the coherent frequency-response check.
    return np.exp(-2j * np.pi * offsets[:, None] * link["tau"]) @ link["taps"]


def _paths(a, b, names, offsets, rule, official):
    counts_a = a["valid"].sum(-1)
    counts_b = b["valid"].sum(-1)
    if counts_a.shape != counts_b.shape or len(names) != counts_a.shape[1]:
        raise ValueError("incompatible link axes")
    peaks, matched_geometry = {}, {}
    examples = []
    failures = paired = outside = object_errors = 0
    for rx, tx in np.ndindex(counts_a.shape):
        x, y = _link(a, rx, tx, official), _link(b, rx, tx, official)
        i, j, rejected, errors, matched = _match(x, y, rule)
        for name, value in matched.items():
            matched_geometry[name] = max(value, matched_geometry.get(name, 0.0))
        paired += len(i) + rejected
        outside += rejected
        ok = len(i) == len(x["tau"]) == len(y["tau"]) and not rejected
        fields = {
            "taps": (x["taps"][i], y["taps"][j]),
            "response": (_response(x, offsets), _response(y, offsets)),
        }
        if not official:
            changed = sum(
                x["object_ids"][p] != y["object_ids"][q] for p, q in zip(i, j, strict=True)
            )
            if changed:
                object_errors += changed
                errors["object_id_mismatches"] = changed
                ok = False
            fields["raw"] = (x["raw"][i], y["raw"][j])
            for k in ("relative_tau_s", "weather_loss_db", "lengths_m", "elevations_deg", "pdp"):
                av, bv = a[k][rx, tx, x["paths"][i]], b[k][rx, tx, y["paths"][j]]
                rtol, atol = _bound(k, av.dtype, "bundle", rule == _CROSS)
                if rule == _CROSS and k in ("lengths_m", "elevations_deg"):
                    rtol, atol = (
                        0,
                        (rule.vertex_m if k == "lengths_m" else np.degrees(rule.direction)),
                    )
                if not np.allclose(av, bv, rtol=rtol, atol=atol):
                    ok = False
                    errors[k + "_mismatch"] = 1
        for k, (av, bv) in fields.items():
            metrics = _complex_error(av, bv, rule)
            ok = ok and metrics["limit_ratio"] <= 1
            errors.update({k + "_" + name: value for name, value in metrics.items()})
        for name, value in errors.items():
            peaks[name] = max(value, peaks.get(name, 0.0))
        if not ok:
            failures += 1
            if len(examples) < 10:
                examples.append(
                    dict(
                        sample=rx,
                        station=names[tx],
                        reference=len(x["tau"]),
                        candidate=len(y["tau"]),
                        paired=len(i) + rejected,
                        matched=len(i),
                        outside_geometry=rejected,
                        **errors,
                    )
                )
    na, nb = int(counts_a.sum()), int(counts_b.sum())
    return dict(
        passed=failures == 0,
        links=int(counts_a.size),
        failed_links=failures,
        reference=na,
        candidate=nb,
        paired=paired,
        matched=paired - outside,
        outside_geometry=outside,
        matched_geometry_max=matched_geometry if paired > outside else None,
        unmatched_reference=na - paired + outside,
        unmatched_candidate=nb - paired + outside,
        object_id_mismatches=None if official else object_errors,
        physical_valid_set_equal=na == nb == paired and not outside,
        valid_counts_equal=bool(np.array_equal(counts_a, counts_b)),
        raw_valid_mask_equal=bool(np.array_equal(a["valid"], b["valid"])),
        offsets_hz=offsets.tolist(),
        max_error=peaks,
        failed_examples=examples,
    )


def _arrays(kind, x, y, cross):
    official = kind == "official"
    ray = official or (kind == "bundle" and x.config["solver"]["backend"] == "sionna")
    if official:
        a, b = ({k: v for group in run.data.values() for k, v in group.items()} for run in (x, y))
    else:
        a, b = x.data, y.data
    _require_equal("tensor names", sorted(a), sorted(b))
    for k in a:
        _require_equal(f"dtype.{k}", a[k].dtype.str, b[k].dtype.str)
    rule = _CROSS if cross else _SAME
    ignored = (_OFFICIAL_PATH if official else _RT_PATH) if ray else set()
    fields = {k: _field(k, a[k], b[k], kind, cross) for k in sorted(a.keys() - ignored)}
    exact = all(v["tensor_bytes_equal"] for v in fields.values())
    result = dict(fields=fields, passed=all(v["passed"] for v in fields.values()))
    if official and "path_gain" in a:
        # Coverage is linear power. Detect lost cells even below the numerical
        # absolute floor and compare the dB residual on co-visible cells.
        u, v = a["path_gain"].astype(float), b["path_gain"].astype(float)
        on = (u > 0) & (v > 0)
        errors = abs(10 * np.log10(u[on]) - 10 * np.log10(v[on]))
        coverage = dict(
            visible_mismatches=int(np.count_nonzero((u > 0) != (v > 0))),
            max_power_error_db=float(errors.max(initial=0)),
        )
        coverage["passed"] = (
            not coverage["visible_mismatches"] and coverage["max_power_error_db"] <= rule.power_db
        )
        result["coverage"] = coverage
        result["passed"] &= coverage["passed"]
    if ray:
        stations = x.config["base_stations" if official else "transmitters"]
        names = [s["name"] for s in stations]
        radio = x.config["radio"]
        offsets = (
            np.array([-0.5, 0.0, 0.5]) * radio["bandwidth_mhz"] * 1e6
            if official
            else a["offsets_hz"]
        )
        ax, bx = a, b
        if "objects" in x.settings:
            from .rt_materials import physical_objects

            ax, bx = (
                physical_objects(d, read(run.root / "metadata.json")["object_map"])
                for run, d in ((x, a), (y, b))
            )
            result["object_identity"] = (
                "triangle signature or legacy name, material and face count within one asset digest"
            )
            result["raw_objects_equal"] = _same_bytes(a["objects"], b["objects"])
        result["paths"] = _paths(ax, bx, names, offsets, rule, official)
        result["passed"] &= result["paths"]["passed"]
        exact = exact and all(_same_bytes(a[k], b[k]) for k in ignored)
    if kind == "joint":
        masks = [r.manifest["outputs"].get("visibility.bin") for r in (x, y)]
        result["visibility_journal_equal"] = masks[0] == masks[1]
        result["passed"] &= result["visibility_journal_equal"]
        exact &= result["visibility_journal_equal"]
    result["tensor_bytes_equal"] = exact
    return result


def _shards(x, y):
    cache_a, cache_b = x.manifest["cache"], y.manifest["cache"]
    _require_equal("ray shards", [r["shard"] for r in cache_a], [r["shard"] for r in cache_b])
    reports = []
    for a, b in zip(cache_a, cache_b, strict=True):
        name = a["shard"]
        left, right = (r.root / "environment" / name for r in (x, y))
        if _kind(left) != "bundle" or _kind(right) != "bundle":
            raise ValueError("unexpected environment shard type")
        r = compare_runs(
            left, right, expected_sha256=a["manifest_sha256"], candidate_sha256=b["manifest_sha256"]
        )
        reports.append(
            dict(
                shard=name,
                paths=r["paths"],
                failed_fields=[k for k, v in r["fields"].items() if not v["passed"]],
                **{
                    k: r[k]
                    for k in (
                        "passed",
                        "same_source",
                        "same_environment",
                        "environment_differences",
                        "tensor_bytes_equal",
                        "reproducible",
                        "independent_runs",
                    )
                },
            )
        )
    return reports


class MaterialMismatch(ValueError):
    """Actual material drift after every other semantic check has passed.

    The report is diagnostic evidence of a failed comparison. It can never
    authorize a successful reproduction.
    """

    def __init__(self, report):
        super().__init__(report["reason"])
        self.report = report


def _settings_differences(kind, x, y):
    if kind != "official":
        _require_equal("run", x, y)
        return []
    a, b = x["official"]["materials"], y["official"]["materials"]
    # Check everything except effective numeric material values first. The
    # original material requests, upstream asset hashes and material names
    # remain exact prerequisites for a diagnostic report.
    other = dict(y, official=dict(y["official"], materials=a))
    _require_equal("run", x, other)
    _require_equal("run.official.materials", sorted(a), sorted(b))
    differences = []
    for name in sorted(a):
        key = f"run.official.materials.{name}"
        _require_equal(key, sorted(a[name]), sorted(b[name]))
        for field in sorted(a[name]):
            u, v = a[name][field], b[name][field]
            if type(u) is type(v) and u == v:
                continue
            if any(type(t) not in (int, float) or not np.isfinite(t) or t < 0 for t in (u, v)):
                raise ValueError(f"invalid {key}.{field}")
            ulps = None
            if all(t <= np.finfo(np.float32).max and float(np.float32(t)) == t for t in (u, v)):
                ulps = abs(int(np.float32(u).view(np.uint32)) - int(np.float32(v).view(np.uint32)))
            differences.append(
                dict(
                    field=f"{key}.{field}",
                    reference=u,
                    candidate=v,
                    absolute_difference=abs(u - v),
                    float32_steps=ulps,
                )
            )
    return differences


def compare_runs(
    reference: str | Path,
    candidate: str | Path,
    *,
    expected_sha256: str | None = None,
    candidate_sha256: str | None = None,
) -> dict:
    """Verify two runs and compare all native observables without changing their files.

    Unsupported formats, integrity failures and incompatible experiments raise
    ValueError. If only effective materials differ, MaterialMismatch.report
    supplies additional diagnostics. Numerical disagreement returns passed=False.
    Require reproducible for an independent same-source reproduction claim.
    """
    left, right = Path(reference), Path(candidate)
    kind = _kind(left)
    _require_equal("run kind", kind, _kind(right))
    if kind not in _PINS:
        raise ValueError(f"unsupported comparison kind: {kind}")
    x, y = _load(left, kind, expected_sha256), _load(right, kind, candidate_sha256)
    _require_equal("resolved_config", x.config, y.config)
    materials = _settings_differences(kind, x.settings, y.settings)
    cross = x.environment["device"] != y.environment["device"]
    same_source = x.environment["source_sha256"] == y.environment["source_sha256"]
    env_differences = [
        k
        for k in sorted(x.environment.keys() | y.environment.keys())
        if k not in x.environment or k not in y.environment or x.environment[k] != y.environment[k]
    ]
    same_env = not env_differences
    independent = x.manifest["run_id"] != y.manifest["run_id"]
    if kind == "bundle" and (x.manifest["cache"] or y.manifest["cache"]):
        independent = False
    report = _arrays(kind, x, y, cross)
    if kind in ("joint", "radar", "signal"):
        shards = _shards(x, y)
        report["environment_shards"] = shards
        for shard in shards:
            same_source &= shard["same_source"]
            same_env &= shard["same_environment"]
            independent &= shard["independent_runs"]
            report["passed"] &= shard["passed"]
            report["tensor_bytes_equal"] &= shard["tensor_bytes_equal"]
    verdict = "outside_tolerance"
    if report["passed"]:
        verdict = "bitwise_equal" if report["tensor_bytes_equal"] else "within_tolerance"
    result = dict(
        schema_id="deeptelecom-run-comparison-v1",
        kind=kind,
        physical_validation="unvalidated",
        policy="cross_device" if cross else "same_environment" if same_env else "same_device",
        reference=x.describe(),
        candidate=y.describe(),
        same_source=same_source,
        same_environment=same_env,
        environment_differences=env_differences,
        same_input_bytes=x.manifest["input_sha256"] == y.manifest["input_sha256"],
        resolved_equivalent=True,
        semantics_equivalent=not materials,
        compared_config_sha256=digest(canonical(x.config)),
        scene=x.manifest["scene"],
        semantics_sha256=digest(canonical(x.settings)),
        independent_runs=independent,
        reproducible=report["passed"] and same_source and independent,
        verdict=verdict,
        statistical_equivalence="not_tested",
        archive_bytes_equal=x.archives == y.archives,
        path_limits=asdict(_CROSS if cross else _SAME),
        **report,
    )
    if materials:
        first = materials[0]
        result.update(
            verdict="rejected",
            passed=False,
            reproducible=False,
            reason=f"incompatible {first['field']}: {first['reference']} vs {first['candidate']}",
            material_differences=materials,
            diagnostic_numerical_verdict=verdict,
            candidate_semantics_sha256=digest(canonical(y.settings)),
        )
        raise MaterialMismatch(result)
    return result
