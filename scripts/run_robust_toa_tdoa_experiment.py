#!/usr/bin/env python3
"""Compare linear and robust TOA/TDOA under live-Sionna impairments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deeptelecom.robust_localization import run_robust_timing_experiment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise-std-s", type=float, default=1.0e-9)
    parser.add_argument("--clock-bias-ns", type=float, default=35.0)
    parser.add_argument("--nlos-fraction", type=float, default=0.25)
    parser.add_argument("--nlos-extra-ns", type=float, default=120.0)
    parser.add_argument("--robust-loss", choices=("soft_l1", "huber", "cauchy", "arctan"), default="cauchy")
    parser.add_argument("--robust-f-scale-m", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args(argv)
    result = run_robust_timing_experiment(
        args.manifest,
        args.out,
        noise_std_s=args.noise_std_s,
        clock_bias_ns=args.clock_bias_ns,
        nlos_fraction=args.nlos_fraction,
        nlos_extra_ns=args.nlos_extra_ns,
        robust_loss=args.robust_loss,
        robust_f_scale_m=args.robust_f_scale_m,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
