"""Verify the frozen manifest and local TARs without fetching any payload."""

import argparse
import json
from pathlib import Path

from .release import verify_release


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = verify_release(args.root, args.report, resume=args.resume)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: result[k] for k in ("state", "shard_counts", "counts")}))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[result["state"]]


if __name__ == "__main__":
    raise SystemExit(main())
