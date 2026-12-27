"""Stable gateway interface for the real MATLAB--Sionna--recovery pipeline.

The gateway delegates numerical work to the checked-in DeepTelecom runner.
This keeps the Sionna runtime isolated in the gateway virtual environment
while exposing a small JSON-compatible interface for agent workers.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Sequence


@dataclass(frozen=True)
class GatewayLayout:
    """Resolved paths for one DeepTelecom checkout."""

    workspace_root: Path
    deeptelecom_root: Path
    runner: Path
    python_executable: Path
    scene_source: Path

    @classmethod
    def from_file(cls, source_file: Path | None = None) -> "GatewayLayout":
        source = (source_file or Path(__file__)).resolve()
        workspace = source.parents[3]
        deeptelecom = workspace / "deeptelecom_journal" / "DeepTelecom_Partial"
        gateway = workspace / "deeptelecom_zijingang_rf_gateway"
        layout = cls(
            workspace_root=workspace,
            deeptelecom_root=deeptelecom,
            runner=deeptelecom / "examples" / "signal_channel_demo" / "run_real_sionna_rfgpt_e2e.py",
            python_executable=gateway / ".venv_gateway312" / "bin" / "python",
            scene_source=gateway / "deeptelecom" / "sionna_runs" / "rt_s9sm9f47" / "scene.xml",
        )
        for path in (layout.runner, layout.python_executable, layout.scene_source):
            if not path.exists():
                raise FileNotFoundError(f"Gateway dependency does not exist: {path}")
        return layout


def build_command(
    layout: GatewayLayout,
    waveform_a: Path,
    waveform_b: Path,
    output_dir: Path,
    *,
    num_samples: int = 2048,
    pilot_length: int = 256,
    noise_std: float = 1e-7,
    max_depth: int = 2,
    scene_profile: str = "bridge",
    weather_config: Path | None = None,
) -> list[str]:
    """Build the deterministic subprocess command used by the gateway."""

    command = [
        str(layout.python_executable), str(layout.runner),
        "--waveform-a", str(waveform_a.expanduser().resolve()),
        "--waveform-b", str(waveform_b.expanduser().resolve()),
        "--output", str(output_dir.expanduser().resolve()),
        "--num-samples", str(int(num_samples)),
        "--pilot-length", str(int(pilot_length)),
        "--noise-std", str(float(noise_std)),
        "--max-depth", str(int(max_depth)),
        "--scene-source", str(layout.scene_source),
        "--scene-profile", scene_profile,
    ]
    if weather_config is not None:
        command.extend(["--weather-config", str(weather_config.expanduser().resolve())])
    return command


def run_real_sionna_gateway(
    waveform_a: Path,
    waveform_b: Path,
    output_dir: Path,
    *,
    layout: GatewayLayout | None = None,
    num_samples: int = 2048,
    pilot_length: int = 256,
    noise_std: float = 1e-7,
    max_depth: int = 2,
    scene_profile: str = "bridge",
    weather_config: Path | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Run the live Sionna experiment and return its manifest and metrics."""

    layout = layout or GatewayLayout.from_file()
    waveform_a = waveform_a.expanduser().resolve()
    waveform_b = waveform_b.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    for path in (waveform_a, waveform_b):
        if not path.is_file():
            raise FileNotFoundError(f"Waveform does not exist: {path}")
    command = build_command(
        layout, waveform_a, waveform_b, output_dir,
        num_samples=num_samples, pilot_length=pilot_length,
        noise_std=noise_std, max_depth=max_depth, scene_profile=scene_profile,
        weather_config=weather_config,
    )
    env = os.environ.copy()
    env.update({"PYTHONHASHSEED": "0", "MPLCONFIGDIR": "/tmp/deeptelecom_mpl", "DEEPTELECOM_GATEWAY_RUN": "1"})
    completed = subprocess.run(
        command, cwd=str(layout.deeptelecom_root), env=env,
        text=True, capture_output=True, timeout=float(timeout_s), check=False,
    )
    stdout_tail = completed.stdout[-4000:]
    stderr_tail = completed.stderr[-4000:]
    if completed.returncode != 0:
        raise RuntimeError(
            f"Sionna gateway failed with exit code {completed.returncode}\n"
            f"stdout:\n{stdout_tail}\nstderr:\n{stderr_tail}"
        )
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Sionna gateway did not produce a manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("propagation", {}).get("live_sionna_rt", False):
        raise RuntimeError("Gateway output is not marked live_sionna_rt=true")
    if not manifest.get("waveforms", {}).get("independent_mat_files", False):
        raise RuntimeError("Gateway output does not confirm independent MAT waveforms")
    return {
        "status": "success", "manifest_path": str(manifest_path),
        "manifest": manifest, "metrics": manifest.get("metrics", {}),
        "command": command, "stdout_tail": stdout_tail, "stderr_tail": stderr_tail,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-a", type=Path, required=True)
    parser.add_argument("--waveform-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=2048)
    parser.add_argument("--pilot-length", type=int, default=256)
    parser.add_argument("--noise-std", type=float, default=1e-7)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--scene-profile", choices=("bridge", "munich"), default="bridge")
    parser.add_argument("--weather-config", type=Path, default=None,
                        help="optional ITU-R weather JSON passed to the live runner")
    parser.add_argument("--timeout-s", type=float, default=900.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = run_real_sionna_gateway(
        args.waveform_a, args.waveform_b, args.output,
        num_samples=args.num_samples, pilot_length=args.pilot_length,
        noise_std=args.noise_std, max_depth=args.max_depth,
        scene_profile=args.scene_profile, weather_config=args.weather_config,
        timeout_s=args.timeout_s,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
