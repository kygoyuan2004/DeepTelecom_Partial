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
        integrated_path = args.out / "integrated_result.json"
        result["integrated_result"] = str(integrated_path)
        integrated_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

