#!/usr/bin/env python3
"""Run a local multi-base-station signal flow with arbitrary MAT bindings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deeptelecom.signal_cli import add_options, run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.set_defaults(signal_op="run")
    add_options(parser)
    parser.add_argument(
        "--expected-transmitters",
        type=int,
        default=4,
        help="Fail early unless the selected template contains this many base stations",
    )
    parser.add_argument(
        "--localization-out",
        type=Path,
        help="Run live TOA/TDOA physical tasks into this separate output directory",
    )
    parser.add_argument(
        "--robust-localization-out",
        type=Path,
        help="Run clock-noise-NLOS linear versus robust TOA/TDOA tasks",
    )
    parser.add_argument("--timing-noise-std-s", type=float, default=1.0e-9)
    parser.add_argument("--clock-bias-ns", type=float, default=35.0)
    parser.add_argument("--nlos-fraction", type=float, default=0.25)
    parser.add_argument("--nlos-extra-ns", type=float, default=120.0)
    parser.add_argument(
        "--robust-loss",
        choices=("soft_l1", "huber", "cauchy", "arctan"),
        default="cauchy",
    )
    parser.add_argument("--robust-f-scale-m", type=float, default=0.2)
    parser.add_argument("--timing-seed", type=int, default=20261229)
    args = parser.parse_args(argv)
    if not args.template:
        parser.error("--template is required for a multi-base-station run")
    from deeptelecom.signals import load_signal

    config = load_signal(args.template)
    if len(config.channel.transmitters) != args.expected_transmitters:
        parser.error(
            f"template contains {len(config.channel.transmitters)} transmitters, expected {args.expected_transmitters}"
        )
    bindings = {name.partition("=")[0] for name in args.waveform}
    expected = {tx.name for tx in config.channel.transmitters}
    if bindings != expected:
        parser.error(f"provide one --waveform TX=PATH for each transmitter: {sorted(expected)}")
    result = run(args)
    if args.localization_out is not None:
        from deeptelecom.localization_flow import run_live_toa_tdoa

        localization = run_live_toa_tdoa(
            args.out / "manifest.json",
            args.localization_out,
        )
        result = {**result, "localization": localization}
    if args.robust_localization_out is not None:
        from deeptelecom.robust_localization import run_robust_timing_experiment

        robust_localization = run_robust_timing_experiment(
            args.out / "manifest.json",
            args.robust_localization_out,
            noise_std_s=args.timing_noise_std_s,
            clock_bias_ns=args.clock_bias_ns,
            nlos_fraction=args.nlos_fraction,
            nlos_extra_ns=args.nlos_extra_ns,
            robust_loss=args.robust_loss,
            robust_f_scale_m=args.robust_f_scale_m,
            seed=args.timing_seed,
        )
        result = {**result, "robust_localization": robust_localization}
    if args.localization_out is not None or args.robust_localization_out is not None:
        integrated_path = args.out / "integrated_result.json"
        result["integrated_result"] = str(integrated_path)
        integrated_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

