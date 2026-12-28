#!/usr/bin/env python3
"""Import and hash an external agentic-sionna-compatible scene package."""

from __future__ import annotations

import argparse
import json

from deeptelecom.scene_import import import_scene_package, verify_scene_import


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-system", default="external")
    parser.add_argument("--coordinate-system", default="x-east-y-north-z-up")
    parser.add_argument("--frequency-hz", type=float)
    args = parser.parse_args(argv)
    record = import_scene_package(
        args.source,
        args.out,
        source_system=args.source_system,
        coordinate_system=args.coordinate_system,
        frequency_hz=args.frequency_hz,
    )
    receipt = verify_scene_import(f"{args.out}/scene_import.json")
    print(json.dumps({"record": record, "verification": receipt}, ensure_ascii=False, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
