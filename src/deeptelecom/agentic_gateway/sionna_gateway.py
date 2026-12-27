# SPDX-License-Identifier: Apache-2.0
# Adapted from kygoyuan2004/DeepTelecom_Partial af1c173, agentic_gateway/sionna_gateway.py.
# Modifications: use the platform runtime, verify inputs, subprocess receipt and all outputs.
"""Explicit local MAT pair to a live Sionna solve. The managed policy boundary is separate."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, replace
from importlib.metadata import distribution
from pathlib import Path

from ..bundle import hash_file
from ..scenes import asset_record, canonical, digest
from ..signal_cli import add_options, configure
from ..signals import verify_signal


def public_scene() -> Path:
    """Locate the public XML without initializing a renderer."""
    return Path(
        distribution("sionna-rt").locate_file("sionna/rt/scenes/munich/munich.xml")
    ).resolve(strict=True)


@dataclass(frozen=True)
class GatewayLayout:
    workspace_root: Path
    deeptelecom_root: Path
    runner: Path
    python_executable: Path
    scene_source: Path

    @classmethod
    def from_file(cls, source_file: Path | None = None) -> GatewayLayout:
        root = Path(source_file or __file__).resolve(strict=True).parents[2]
        runner = root / "deeptelecom" / "_signal_runner.py"
        if not runner.is_file():
            raise FileNotFoundError("missing platform signal runner")
        return cls(root, root, runner, Path(sys.executable), public_scene())


def _path(p):
    return Path(p).expanduser().resolve().as_posix()


def build_command(
    layout,
    waveform_a,
    waveform_b,
    output_dir,
    *,
    num_samples=2048,
    pilot_length=256,
    noise_std=1e-7,
    max_depth=2,
    scene_profile="munich",
    weather_config=None,
    kernel="linear",
    device="cpu",
    key=None,
    sample_rate_hz=None,
    bandwidth_hz=None,
    frequency_hz=None,
    delay_limit=None,
):
    """Use the historical linear kernel unless explicitly selecting the platform sinc kernel."""
    command = [
        str(layout.python_executable),
        "-I",
        "-B",
        "-X",
        "utf8",
        str(layout.runner),
        "--waveform-a",
        _path(waveform_a),
        "--waveform-b",
        _path(waveform_b),
        "--output",
        _path(output_dir),
        "--num-samples",
        str(num_samples),
        "--pilot-length",
        str(pilot_length),
        "--noise-std",
        str(noise_std),
        "--max-depth",
        str(max_depth),
        "--scene-source",
        Path(layout.scene_source).as_posix(),
        "--scene-profile",
        scene_profile,
        "--kernel",
        kernel,
        "--device",
        device,
    ]
    if weather_config is not None:
        command.extend(["--weather-config", _path(weather_config)])
    if key is not None:
        if not isinstance(key, str) or not key or key.startswith("-"):
            raise ValueError("expected a waveform variable name")
        command.extend(["--key", key])
    for opt, x in [
        ("frequency-hz", frequency_hz),
        ("bandwidth-hz", bandwidth_hz),
        ("sample-rate-hz", sample_rate_hz),
        ("delay-limit", delay_limit),
    ]:
        if x is not None:
            if (
                type(x) not in (int, float)
                or not math.isfinite(x)
                or opt == "delay-limit"
                and type(x) is not int
            ):
                raise ValueError("invalid signal option " + opt)
            command.extend(["--" + opt, str(x)])
    return command


def _check_layout(layout, scene_source, scene_profile):
    default = GatewayLayout.from_file()
    if layout is None:
        layout = default
    for field in ("runner", "python_executable", "deeptelecom_root"):
        if not Path(getattr(layout, field)).samefile(getattr(default, field)):
            raise ValueError("gateway runtime must belong to the active SDK")
    if scene_source is not None:
        layout = replace(layout, scene_source=Path(scene_source).expanduser().resolve(strict=True))
    scene = layout.scene_source.resolve(strict=True)
    if scene_profile not in ("munich", "bridge", "persistent"):
        raise ValueError("unknown gateway scene profile")
    if scene_profile in ("bridge", "persistent") and scene.samefile(default.scene_source):
        raise ValueError("Bridge and persistent profiles require an explicit local XML geometry")
    if scene_profile == "munich" and scene != default.scene_source:
        raise ValueError("Munich requires the packaged Sionna geometry")
    return replace(default, scene_source=scene)


def run_real_sionna_gateway(
    waveform_a,
    waveform_b,
    output_dir,
    *,
    layout=None,
    num_samples=2048,
    pilot_length=256,
    noise_std=1e-7,
    max_depth=2,
    scene_source=None,
    scene_profile="munich",
    weather_config=None,
    timeout_s=900.0,
    kernel="linear",
    device="cpu",
    key=None,
    sample_rate_hz=None,
    bandwidth_hz=None,
    frequency_hz=None,
    delay_limit=None,
):
    """Verify two distinct local MAT payloads and a fresh run in the current environment."""
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout must be finite and positive")
    if any(type(value) is not int for value in (num_samples, pilot_length, max_depth)):
        raise ValueError("noninteger gateway sampling or solver option")
    if type(noise_std) not in (int, float) or not math.isfinite(noise_std):
        raise ValueError("invalid noise")
    if kernel not in ("sinc", "linear") or device not in ("cpu", "gpu"):
        raise ValueError("unexpected kernel or device")
    layout = _check_layout(layout, scene_source, scene_profile)
    output = Path(output_dir).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output = output.resolve()
    pair = [Path(w).expanduser().resolve(strict=True) for w in (waveform_a, waveform_b)]
    if any(w.suffix.lower() != ".mat" for w in pair) or pair[0].samefile(pair[1]):
        raise ValueError("provide two distinct local MAT files")
    command = build_command(
        layout,
        *pair,
        output,
        num_samples=num_samples,
        pilot_length=pilot_length,
        noise_std=noise_std,
        max_depth=max_depth,
        scene_profile=scene_profile,
        weather_config=weather_config,
        kernel=kernel,
        device=device,
        key=key,
        sample_rate_hz=sample_rate_hz,
        bandwidth_hz=bandwidth_hz,
        frequency_hz=frequency_hz,
        delay_limit=delay_limit,
    )
    opts = argparse.ArgumentParser(allow_abbrev=False)
    add_options(opts)
    opts.set_defaults(signal_op="run")
    c, _, local = configure(opts.parse_args(command[6:]))
    resolved = digest(canonical(c.model_dump()) + b"\n")
    assets = asset_record(c.channel.scene, local)
    bindings = {p: hash_file(p) for p in pair}
    if weather_config is not None:
        weather = Path(weather_config).expanduser().resolve(strict=True)
        bindings[weather] = hash_file(weather)
    try:
        completed = subprocess.run(
            command,
            cwd=layout.deeptelecom_root,
            timeout=timeout_s,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("signal worker exceeded timeout") from exc
    stdout = completed.stdout[-4000:]
    stderr = completed.stderr[-4000:]
    if completed.returncode:
        raise RuntimeError(f"signal worker exit {completed.returncode}\n{stdout}\n{stderr}")
    marker = "DEEPTELECOM_SIGNAL_SHA256="
    pins = [
        line[len(marker) :] for line in completed.stdout.splitlines() if line.startswith(marker)
    ]
    if len(pins) != 1:
        raise RuntimeError("signal worker did not return a unique receipt")
    verified = verify_signal(output, expected_sha256=pins[0])
    if (
        verified["request_sha256"] != resolved
        or verified["budget"]["assets"] != assets
        or any(hash_file(p) != v for p, v in bindings.items())
        or not verified["waveforms"]["independent_mat_files"]
        or any(
            verified["waveforms"][tx.name]["sha256"] != bindings[path]
            for tx, path in zip(c.channel.transmitters, pair, strict=True)
        )
    ):
        raise RuntimeError("signal result differs from the bound request")
    path = output / "manifest.json"
    raw = path.read_bytes()
    if digest(raw) != verified["signal_manifest_sha256"]:
        raise RuntimeError("changed signal manifest")
    manifest = json.loads(raw)
    if not manifest["propagation"]["live_sionna_rt"]:
        raise RuntimeError("missing live Sionna RT propagation")
    return dict(
        status="success",
        manifest_path=str(path),
        signal_sha256=pins[0],
        manifest_sha256=digest(raw),
        manifest=manifest,
        metrics=manifest["metrics"],
        command=command,
        stdout_tail=stdout,
        stderr_tail=stderr,
        run_id=verified["run_id"],
    )


def add_gateway_arguments(parser, *, require_waveforms=True):
    for opt in ("waveform-a", "waveform-b"):
        parser.add_argument("--" + opt, type=Path, required=require_waveforms)
    parser.add_argument("--output", dest="output_dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=2048)
    parser.add_argument("--pilot-length", type=int, default=256)
    parser.add_argument("--noise-std", type=float, default=1e-7)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--key")
    parser.add_argument("--sample-rate-hz", type=float)
    parser.add_argument("--bandwidth-hz", type=float)
    parser.add_argument("--frequency-hz", type=float)
    parser.add_argument("--delay-limit", type=int)
    parser.add_argument(
        "--scene-profile", choices=["bridge", "persistent", "munich"], default="munich"
    )
    parser.add_argument("--scene-source", type=Path)
    parser.add_argument("--weather-config", type=Path)
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--kernel", choices=["linear", "sinc"], default="linear")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_gateway_arguments(parser)
    result = run_real_sionna_gateway(**vars(parser.parse_args(argv)))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
