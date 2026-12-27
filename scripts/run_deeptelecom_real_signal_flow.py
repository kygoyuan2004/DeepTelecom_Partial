# SPDX-License-Identifier: Apache-2.0
# Ported from kygoyuan2004/DeepTelecom_Partial af1c173.
# Changes: optional local MATLAB isolated here. All solving uses the installed SDK.
"""Run the two-MAT signal flow. The optional MATLAB generator requires RF-GPT and LTE Toolbox."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deeptelecom.agentic_gateway.sionna_gateway import add_gateway_arguments
from deeptelecom.signal_flow import run_signal_flow


def _generate(out, timeout):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    root = os.getenv("DEEPTELECOM_RFGPT_ROOT")
    if not root or not (Path(root) / "MATLAB_WaveGen_202608" / "generators").is_dir():
        raise FileNotFoundError("set DEEPTELECOM_RFGPT_ROOT to a trusted RF-GPT checkout")
    exe = os.environ.get("DEEPTELECOM_MATLAB") or shutil.which("matlab")
    if not exe or not Path(exe).is_file():
        raise FileNotFoundError("set DEEPTELECOM_MATLAB to the local MATLAB executable")
    scripts = Path(__file__).resolve().parent
    # All paths are data. Never interpolate a caller-supplied path into MATLAB code.
    env = {
        **os.environ,
        "DEEPTELECOM_PAIR_DIR": str(out.absolute()),
        "DEEPTELECOM_RFGPT_ROOT": str(Path(root).resolve()),
    }
    subprocess.run(
        [
            str(Path(exe).resolve()),
            "-batch",
            (
                "addpath('"
                + scripts.as_posix().replace("'", "''")
                + "'); run_rfgpt_lte_two_waveforms(getenv('DEEPTELECOM_PAIR_DIR'))"
            ),
        ],
        cwd=scripts,
        env=env,
        timeout=timeout,
        check=True,
    )
    return [out / "train" / f"LTE_UL_{i:06d}.mat" for i in (1, 2)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_gateway_arguments(parser, require_waveforms=False)
    parser.add_argument("--generate-matlab", action="store_true")
    parser.add_argument("--report", type=Path)
    options = vars(parser.parse_args(argv))
    if options.pop("generate_matlab"):
        if options["waveform_a"] or options["waveform_b"]:
            parser.error("choose explicit MAT inputs or --generate-matlab")
        out = options["output_dir"].expanduser()
        if out.exists() or out.is_symlink():
            parser.error("choose a fresh result directory")
        options["waveform_a"], options["waveform_b"] = _generate(
            out.with_name(out.name + ".matlab"), options["timeout_s"]
        )
    if not (options["waveform_a"] and options["waveform_b"]):
        parser.error("supply both MAT files or use --generate-matlab")
    print(json.dumps(run_signal_flow(**options), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
