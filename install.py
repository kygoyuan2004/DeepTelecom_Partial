"""Install this distribution in a new local Python 3.11+ environment."""

import argparse
import hashlib
import subprocess
import sys
import venv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run the CPU acceptance checks")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or newer to run this installer.")
    wheel = root / "deeptelecom-0.3.0-py3-none-any.whl"
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != (
        "eb644f9b9cd909cac3a8f02a739f536e06f68cf104efc070fe1782f7553e5e45"
    ):
        parser.error("Wheel checksum mismatch. Extract a fresh copy.")
    env = root / ".venv"
    if env.exists() or env.is_symlink():
        parser.error("A .venv already exists. Extract into a fresh directory.")
    venv.create(env, with_pip=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(
        [python, "-I", "-m", "pip", "install", "--disable-pip-version-check", wheel],
        cwd=root,
        check=True,
    )
    subprocess.run([python, "-I", "-m", "deeptelecom", "--version"], cwd=root, check=True)
    if args.check:
        subprocess.run(
            [python, "tools/acceptance.py", "--out", "outputs/check"], cwd=root, check=True
        )
    print("Python:", python)


if __name__ == "__main__":
    main()
