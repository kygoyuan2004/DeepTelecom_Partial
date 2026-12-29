#!/usr/bin/env python3
"""Convert GLB/glTF or OSM XML geometry into a Sionna XML scene package."""

from __future__ import annotations

import argparse
import json

from deeptelecom.scene_geometry import convert_scene_geometry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--frequency-hz", type=float)
    parser.add_argument("--default-building-height-m", type=float, default=9.0)
    args = parser.parse_args(argv)
    result = convert_scene_geometry(
        args.source,
        args.out,
        frequency_hz=args.frequency_hz,
        default_building_height_m=args.default_building_height_m,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

