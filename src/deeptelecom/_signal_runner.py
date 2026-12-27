"""Worker for the explicitly invoked, local MAT interface."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deeptelecom.signal_cli import add_options, run

    args = argparse.ArgumentParser(allow_abbrev=False)
    args.set_defaults(signal_op="run")
    add_options(args)
    result = run(args.parse_args())
    print("DEEPTELECOM_SIGNAL_SHA256=" + result["signal_sha256"])
