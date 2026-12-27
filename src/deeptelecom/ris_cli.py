"""File adapters for the RIS SDK. Profiles, controls and generated channels are distinct."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import generate, hash_file, read, verify, write
from .config import load_config, validate
from .ris_band import band_power, band_program
from .ris_calibration import calibrate_panel, export_probe, probe, read_observations, read_panel
from .ris_flight import PanelTrack, flight_channel
from .ris_link import LinkCalibration, fit_link, link_observables
from .ris_optimize import program
from .ris_program import BAND_OBJECTIVE, OBJECTIVE, command_bytes, verify_program


def register(sub):
    parser = sub.add_parser(
        "ris", help="plan a sweep, fit offsets, synthesize controls, or replay a flight"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("fit-csi", "predict-csi"):
        cmd = actions.add_parser(action, help="fixed-link, binary-state empirical CSI")
        cmd.add_argument("path", type=Path, metavar="NPZ")
        cmd.add_argument("--out", type=Path, required=True)
        if action == "fit-csi":
            cmd.add_argument("--holdout", type=Path, help="independent measured sweep")
        else:
            exclusive = cmd.add_mutually_exclusive_group(required=True)
            exclusive.add_argument(
                "--commands", type=Path, help="candidate command book without CSI"
            )
            exclusive.add_argument("--tone", type=int, help="synthesize for a single tone ID")
    actions.add_parser("verify-program").add_argument("path", type=Path)
    actions.add_parser("verify-map").add_argument("path", type=Path)
    for action in ["scan", "probe", "fit", "optimize", "flight", "fit-link", "refine", "map"]:
        cmd = actions.add_parser(action)
        cmd.add_argument("path", type=Path, metavar="CONFIG")
        cmd.add_argument("--out", type=Path, required=True)
        if action == "scan":
            cmd.add_argument("--objective", choices=("worst", "sum", "reference"), default="worst")
        if action == "map":
            for axis in ("x", "y"):
                cmd.add_argument(
                    "--" + axis + "-m", nargs=2, type=float, required=True, metavar=("MIN", "MAX")
                )
            cmd.add_argument("--z-m", type=float, required=True)
            cmd.add_argument("--columns", type=int, default=81)
            cmd.add_argument("--rows", type=int, default=61)
            cmd.add_argument("--threshold-dbm", type=float, default=-80.0)
        if action == "refine":
            cmd.add_argument("--factor", required=True, type=int)
        if action == "fit":
            cmd.add_argument("--plan", type=Path, required=True)
            for flag, desc in (
                ("--also", "additional training sweep"),
                ("--holdout", "independent evaluation sweep"),
            ):
                cmd.add_argument(
                    flag,
                    action="append",
                    nargs=3,
                    default=[],
                    type=Path,
                    metavar=("CONFIG", "PLAN", "CSV"),
                    help=desc,
                )
            cmd.add_argument(
                "--observations", type=Path, required=True, help="CSV with k,real,imag"
            )
            cmd.add_argument(
                "--source", choices=["complex_measurement", "synthetic_test"], required=True
            )
        if action == "optimize":
            cmd.add_argument("--objective", choices=["carrier", "band-power"], default="carrier")
            cmd.add_argument("--profile", type=Path, help="per-cell calibration from ris fit")
        if action in ("flight", "fit-link"):
            cmd.add_argument(
                "--command-family",
                choices=("passive_zero", "programmed"),
                help="Acquisition protocol. A programmed track may contain zero masks.",
            )
            cmd.add_argument(
                "--track",
                type=Path,
                required=True,
                help="NPZ with time_s, position_m, rpy_rad, states",
            )
            cmd.add_argument(
                "--aim-m",
                nargs=3,
                type=float,
                metavar=("X", "Y", "Z"),
                required=action == "fit-link",
            )
            if action == "flight":
                cmd.add_argument("--profile", type=Path, help="S21 instrument gain from fit_link")
                cmd.add_argument("--observations", type=Path, help="Unseen CSV with time_s,s21_db")
                cmd.add_argument("--group", help="Held-out acquisition group ID")
            else:
                cmd.add_argument(
                    "--observations", type=Path, required=True, help="CSV with time_s,s21_db"
                )
                cmd.add_argument("--group", required=True, help="calibration session ID")
                cmd.add_argument("--source-id", required=True)
                cmd.add_argument("--nominal-gain-db", required=True, type=float)
                cmd.add_argument(
                    "--model", choices=("bias", "background", "pointing", "affine"), default="bias"
                )


def _flight(c, args, out):
    names = {"time_s", "position_m", "rpy_rad", "states"}
    with np.load(args.track, allow_pickle=False) as raw:
        if set(raw.files) != names:
            raise ValueError(f"expected exactly {sorted(names)}")
        track = PanelTrack(**{name: raw[name] for name in names})
    if args.command_family == "passive_zero" and np.any(track.states):
        raise ValueError("passive_zero requires all zero states")
    track.check(c)
    if args.action == "flight":
        if (args.observations is None) != (args.group is None) or (
            args.observations and not args.profile
        ):
            raise ValueError("evaluation requires --observations, --group and --profile together")
    if args.observations:
        with args.observations.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            if next(rows, None) != ["time_s", "s21_db"]:
                raise ValueError("expected time_s,s21_db")
            y = []
            for k, row in enumerate(rows):
                if len(row) != 2 or k >= len(track.time_s) or float(row[0]) != track.time_s[k]:
                    raise ValueError("observation timestamps do not match track")
                y.append(float(row[1]))
        if len(y) != len(track.time_s):
            raise ValueError("incomplete flight observations")
    if args.action == "fit-link":
        h, angle = link_observables(c, track, args.aim_m)
        family = args.command_family or "programmed"
        model = fit_link(
            c,
            h,
            angle,
            y,
            [args.group] * len(y),
            nominal_gain_db=args.nominal_gain_db,
            source_id=args.source_id,
            pointing=args.model == "pointing",
            background=args.model == "background",
            affine=args.model == "affine",
            site_aim_m=args.aim_m,
            command_family=family,
        )
        write(out / "profile.json", model.model_dump())
        summary = dict(
            frames=len(y),
            model=args.model,
            aim_m=args.aim_m,
            track_sha256=hash_file(args.track),
            config_sha256=hash_file(args.path),
            csv_sha256=hash_file(args.observations),
            profile_sha256=hash_file(out / "profile.json"),
            training_mae_db=float(np.mean(abs(model.correct(h, angle) - y))),
        )
        write(out / "fit.json", summary)
        return summary
    if bool(args.profile) != bool(args.aim_m):
        raise ValueError("provide --profile and --aim-m together")
    assessment = {}
    if args.profile:
        model = LinkCalibration.model_validate(read(args.profile))
        if args.observations:
            signals, evaluation = model.evaluate(
                c, track, args.aim_m, y, group=args.group, command_family=args.command_family
            )
            assessment = dict(evaluation=evaluation, csv_sha256=hash_file(args.observations))
        else:
            signals = model.predict(c, track, args.aim_m, command_family=args.command_family)
    else:
        signals = {"channel": flight_channel(c, track)}
    np.savez_compressed(out / "channel.npz", time_s=track.time_s, **signals)
    summary = {
        **assessment,
        "frames": len(track.time_s),
        "source": "simulation",
        "track_sha256": hash_file(args.track),
        "config_sha256": hash_file(args.path),
        "output_sha256": hash_file(out / "channel.npz"),
        "profile_sha256": hash_file(args.profile) if args.profile else None,
        "aim_m": args.aim_m,
        "command_family": args.command_family or (model.command_family if args.profile else None),
        "extrapolated": int(np.sum(signals.get("extrapolated", False))),
    }
    write(out / "flight.json", summary)
    return summary


def _optimize(c, args, out):
    if args.profile:
        (out / "profile.json").write_bytes(args.profile.read_bytes())
        model = read_panel(out / "profile.json")
        base = model.apply(c, compensate=False)
    else:
        base = c
    use_band = args.objective == "band-power"
    q = band_program(base) if use_band else program(base)
    before = generate(base)
    after = generate(q)
    after.export(out / "result")
    verify(out / "result")
    write(out / "optimized.json", q.model_dump())
    ref = after.data["reference"].tolist()
    (out / "commands.csv").write_bytes(command_bytes(after))
    summary = {
        "objective": BAND_OBJECTIVE if use_band else OBJECTIVE,
        **(
            dict(
                before_band_dbm=_finite(band_power(base, before.data)),
                optimized_band_dbm=_finite(band_power(q, after.data)),
            )
            if use_band
            else {}
        ),
        "optimized_sha256": hash_file(out / "optimized.json"),
        "reference": ref,
        "config_sha256": hash_file(args.path),
        "profile_sha256": hash_file(args.profile) if args.profile else None,
        "before_carrier_dbm": _finite(before.data["coverage_dbm"][1, 10]),
        "optimized_carrier_dbm": _finite(after.data["coverage_dbm"][1, 10]),
        "commands_sha256": hash_file(out / "commands.csv"),
        "result_sha256": hash_file(out / "result/run_manifest.json"),
    }
    write(out / "comparison.json", summary)
    verify_program(out)
    return summary


def _finite(x):
    return float(x) if np.isfinite(x) else None


def _csi(args, out):
    from .ris_csi import CSIProfile, CSISweep, fit_csi

    summary = dict(
        input_sha256=hash_file(args.path),
        action=args.action,
        physical_validation="unvalidated",
        scope="Empirical fixed-link binary response in acquisition units. No hardware validation or transmission.",
    )
    book = None
    if args.action == "fit-csi":
        train = CSISweep.load(args.path)
        model = fit_csi(train)
        model.save(out / "profile.npz")
        summary.update(
            training_commands=len(train.states),
            condition=model.condition,
            profile_sha256=hash_file(out / "profile.npz"),
        )
        if args.holdout:
            book = CSISweep.load(args.holdout)
            summary["holdout_sha256"] = hash_file(args.holdout)
            summary["evaluation"] = model.evaluate(book)
    else:
        model = CSIProfile.load(args.path)
        if args.commands:
            book = CSISweep.load(args.commands, measured=False)
            summary["commands_sha256"] = hash_file(args.commands)
        else:
            params = model.training.axes()
            params["states"] = model.optimize(args.tone)[None]
            book = CSISweep(**params)
            summary["optimized_tone_id"] = args.tone
    summary.update(
        link_id=model.training.link_id,
        center_hz=model.training.center_hz,
        tones=len(model.training.tone_id),
    )
    if book is not None:
        pred = model.predict(book)
        norm = float(np.max(abs(pred)))
        if not 0 < norm < np.inf:
            raise ValueError("no usable predicted signal")
        idx = int(np.argmax(np.mean(abs(pred / norm) ** 2, axis=1)))
        np.savez(out / "prediction.npz", **book.axes(), predicted_csi=pred)
        np.savetxt(out / "selected.csv", book.states[idx], fmt="%d", delimiter=",")
        summary.update(
            selected_index=idx,
            prediction_sha256=hash_file(out / "prediction.npz"),
            selected_sha256=hash_file(out / "selected.csv"),
        )
    write(out / "csi.json", summary)
    return summary


def run(args):
    if args.action == "verify-program":
        return verify_program(args.path)
    if args.action == "verify-map":
        from .ris_coverage import verify_map

        return verify_map(args.path)
    is_csi = args.action in ("fit-csi", "predict-csi")
    if not is_csi:
        c = load_config(args.path)
        validate(c)
        if c.ris is None:
            raise ValueError("RIS configuration required")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".ris-") as temp:
        out = Path(temp) / "product"
        if args.action == "probe":
            result = export_probe(c, out)
        else:
            out.mkdir()
            if is_csi:
                result = _csi(args, out)
            elif args.action == "fit":

                def capture(config, plan, observations):
                    if read(plan) != probe(config):
                        raise ValueError("probe plan does not match the reference configuration")
                    return config, read_observations(observations, config)

                if len(args.also) >= 64 or len(args.holdout) > 64:
                    raise ValueError("at most 64 sweeps per split")
                training = [capture(c, args.plan, args.observations)]
                training.extend(capture(load_config(p), plan, y) for p, plan, y in args.also)
                held = [capture(load_config(p), plan, y) for p, plan, y in args.holdout]
                model, audit = calibrate_panel(training, source=args.source, holdout=held)
                write(out / "profile.json", model.model_dump())
                result = {
                    **audit,
                    "samples": model.samples,
                    "clipped_cells": model.clipped_cells,
                    "residual_rms": model.residual_rms,
                    "csv_sha256": hash_file(args.observations),
                    "profile_sha256": hash_file(out / "profile.json"),
                }
                write(out / "fit.json", result)
            elif args.action == "scan":
                from .ris_codebook import scan_codebook

                q, result = scan_codebook(c, args.objective)
                generate(q).export(out / "result")
                verify(out / "result")
                write(out / "selected.json", q.model_dump())
                result.update(
                    config_sha256=hash_file(args.path),
                    result_sha256=hash_file(out / "result/run_manifest.json"),
                )
                write(out / "scan.json", result)
            elif args.action == "map":
                from .ris_coverage import CoverageGrid, export_map, verify_map

                grid = CoverageGrid(
                    x_m=args.x_m,
                    y_m=args.y_m,
                    z_m=args.z_m,
                    columns=args.columns,
                    rows=args.rows,
                    threshold_dbm=args.threshold_dbm,
                )
                result = export_map(c, grid, out)
                verify_map(out)
            elif args.action == "refine":
                from .ris_aperture import refine_ris

                q = refine_ris(c, args.factor)
                before = generate(c)
                after = generate(q)
                after.export(out / "result")
                verify(out / "result")
                write(out / "refined.json", q.model_dump())
                write(out / "original.json", c.model_dump())
                result = dict(
                    factor=args.factor,
                    independent_cells=c.ris.rows * c.ris.columns,
                    integration_points=q.ris.rows * q.ris.columns,
                    point_dbm=_finite(before.data["coverage_dbm"][1, 10]),
                    integrated_dbm=_finite(after.data["coverage_dbm"][1, 10]),
                    scope="simulation only, hold the original commands fixed",
                    original_sha256=hash_file(out / "original.json"),
                    result_sha256=hash_file(out / "result/run_manifest.json"),
                )
                write(out / "quadrature.json", result)
            elif args.action == "optimize":
                result = _optimize(c, args, out)
            else:
                result = _flight(c, args, out)
        if args.out.exists():
            raise FileExistsError(args.out)
        out.rename(args.out)
    return result
