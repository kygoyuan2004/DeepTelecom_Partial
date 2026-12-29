#!/usr/bin/env python3
"""Compile a natural-language scene request into a Sionna-compatible package."""

from __future__ import annotations

import argparse
import json

from deeptelecom.scene_compiler import compile_scene_prompt_to_package


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--agentic-repo")
    parser.add_argument("--geometry-source", help="GLB/glTF or OSM XML geometry to convert")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = compile_scene_prompt_to_package(
        args.prompt,
        args.out,
        agentic_repo=args.agentic_repo,
        seed=args.seed,
        geometry_source=args.geometry_source,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["verification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
