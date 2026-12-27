#!/usr/bin/env python3
"""Run and report the reproducible DeepTelecom real signal/channel flow.

The flow is intentionally thin. MATLAB produces two independent RFGPT UL
waveforms, the live Sionna RT runner converts the path-level CIR to channel
artifacts, and ``signal_channel`` performs multi-point pilot separation and
recovery. The resulting manifest and a human-readable report are written to
one output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
REAL_RUNNER = REPO_ROOT / "examples/signal_channel_demo/run_real_sionna_rfgpt_e2e.py"
MATLAB_SCRIPT = REPO_ROOT / "scripts/run_rfgpt_lte_two_waveforms.m"
DEFAULT_WAVEFORM_DIR = REPO_ROOT / "scripts/artifacts/rfgpt_lte_matlab_two/train"
DEFAULT_WAVEFORM_A = DEFAULT_WAVEFORM_DIR / "LTE_UL_000001.mat"
DEFAULT_WAVEFORM_B = DEFAULT_WAVEFORM_DIR / "LTE_UL_000002.mat"
DEFAULT_OUTPUT = WORKSPACE_ROOT / ".tmp/deeptelecom_real_signal_flow"


def _sionna_environment() -> dict[str, str]:
    """Prepare a clean LLVM/zstd environment for the child Sionna runner."""
    env = os.environ.copy()
    env.pop("DEEPTELECOM_SIONNA_ENV_READY", None)
    gateway = WORKSPACE_ROOT / "deeptelecom_zijingang_rf_gateway"
    llvm = gateway / "tools/llvm18/llvm@18/18.1.8/lib/libLLVM.dylib"
    zstd = gateway / "tools/llvm18/zstd/1.6.0/lib"
    if llvm.is_file():
        env["DRJIT_LIBLLVM_PATH"] = str(llvm)
        env["DYLD_LIBRARY_PATH"] = os.pathsep.join([str(zstd), str(llvm.parent)])
    env["MPLCONFIGDIR"] = "/tmp/deeptelecom_mpl"
    return env


def _run_matlab(output_dir: Path) -> None:
    """Generate the two MATLAB artifacts using the current user account."""
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("HOME", str(Path.home()))
    env.setdefault("USER", os.environ.get("USER", ""))
    env.setdefault("LOGNAME", os.environ.get("LOGNAME", env.get("USER", "")))
    configured = os.environ.get("DEEPTELECOM_MATLAB")
    matlab = Path(configured).expanduser() if configured else None
    if matlab is None or not matlab.is_file():
        discovered = shutil.which("matlab")
        matlab = Path(discovered) if discovered else None
    if matlab is None or not matlab.is_file():
        raise FileNotFoundError(
            "MATLAB executable not found. Set DEEPTELECOM_MATLAB or put matlab on PATH."
        )
    command = f"run('{MATLAB_SCRIPT.as_posix()}')"
    subprocess.run([str(matlab), "-batch", command], cwd=REPO_ROOT,
                   env=env, check=True)


def _run_sionna(args: argparse.Namespace, waveform_a: Path, waveform_b: Path) -> Path:
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    gateway_python = WORKSPACE_ROOT / "deeptelecom_zijingang_rf_gateway/.venv_gateway312/bin/python"
    python_executable = gateway_python if gateway_python.is_file() else Path(sys.executable)
    command = [
        str(python_executable), str(REAL_RUNNER),
        "--waveform-a", str(waveform_a),
        "--waveform-b", str(waveform_b),
        "--output", str(output),
        "--num-samples", str(args.num_samples),
        "--pilot-length", str(args.pilot_length),
        "--noise-std", str(args.noise_std),
        "--max-depth", str(args.max_depth),
        "--scene-profile", args.scene_profile,
    ]
    if args.scene_source is not None:
        command.extend(["--scene-source", str(args.scene_source.expanduser().resolve())])
    if args.weather_config is not None:
        command.extend(["--weather-config", str(args.weather_config.expanduser().resolve())])
    subprocess.run(command, cwd=REPO_ROOT, env=_sionna_environment(), check=True)
    manifest = output / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"Sionna runner did not write {manifest}")
    return manifest


def _fmt_percent(value: float) -> str:
    return f"{100.0 * float(value):.3f}%"


def _write_allocator_preview(manifest_path: Path) -> Path:
    """Create an auditable control-plane preview from the live manifest."""
    from agentic_gateway import gateway_state_from_manifest
    from agentic_gateway.allocator import TaskRequest, allocate_tasks

    state, provenance = gateway_state_from_manifest(manifest_path)
    receivers = sorted({receiver for station in state.base_stations for receiver in station.link_sinr_db})
    tasks = [TaskRequest(
        task_id=f"record-iq-{receiver}", task_type="record_iq", receiver_id=receiver,
        required_capabilities=frozenset({"record_iq"}), priority=2,
    ) for receiver in receivers]
    tasks.extend(TaskRequest(
        task_id=f"estimate-channel-{receiver}", task_type="estimate_channel", receiver_id=receiver,
        required_capabilities=frozenset({"estimate_channel"}), priority=1,
    ) for receiver in receivers)
    decision = allocate_tasks(state, tasks)
    preview = {
        "schema_version": "deeptelecom-gateway-preview-v0",
        "manifest": provenance,
        "gateway_state": {
            "gateway_id": state.gateway_id,
            "run_id": state.run_id,
            "base_stations": [station.base_station_id for station in state.base_stations],
        },
        "decision": decision,
    }
    target = manifest_path.parent / "allocator_preview.json"
    target.write_text(json.dumps(preview, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def _write_report(manifest_path: Path, report_path: Path, command_hint: str, allocator_preview: Path) -> None:
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    waveforms = manifest.get("waveforms", {})
    sionna = manifest.get("sionna", {})
    receiver = manifest.get("receiver", {})
    metrics = manifest.get("metrics", {})
    lines = [
        "# DeepTelecom real signal/channel experiment",
        "",
        "This report was generated from the manifest beside this file.",
        "The run uses two independent MATLAB RFGPT waveforms, live Sionna RT",
        "path solving, path-level CIR and CFR artifacts, and multi-point",
        "pilot-based source separation in `signal_channel`.",
        "",
        "## Reproduction",
        "",
        "```bash",
        command_hint,
        "```",
        "",
        "## Inputs and channel",
        "",
        f"- Sample rate: {float(waveforms.get('sample_rate_hz', 0.0)):.0f} Hz",
        f"- Payload samples: {waveforms.get('payload_samples', 'unknown')}",
        f"- Independent MAT files: {waveforms.get('independent_mat_files', False)}",
        f"- Sionna backend: {manifest.get('propagation', {}).get('backend', 'unknown')}",
        f"- Live Sionna RT: {manifest.get('propagation', {}).get('live_sionna_rt', False)}",
        f"- Scene: {sionna.get('scene_source', 'unknown')}",
        f"- Scene profile: {sionna.get('scene_profile', 'unknown')}",
        f"- Solver variant: {sionna.get('solver_variant', 'unknown')}",
        f"- Weather attenuation: {manifest.get('propagation', {}).get('weather_attenuation', False)}",
        f"- Maximum path depth: {manifest.get('propagation', {}).get('max_depth', 'unknown')}",
        f"- Pilot length: {receiver.get('pilot_length', 'unknown')}",
        f"- Guard samples: {receiver.get('guard_samples', 'unknown')}",
        "",
        "## Recovery metrics",
        "",
        "| Receiver | Pilot residual | Block residual | Source | NMSE | EVM RMS |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for receiver_id, record in metrics.items():
        for source_id, source in record.get("sources", {}).items():
            lines.append(
                f"| {receiver_id} | {_fmt_percent(record.get('pilot_fit_relative_residual', 0.0))} "
                f"| {_fmt_percent(record.get('mean_block_fit_relative_residual', 0.0))} "
                f"| {source_id} | {float(source.get('nmse', 0.0)):.6g} "
                f"| {_fmt_percent(source.get('evm_rms', 0.0))} |"
            )
    lines.extend([
        "",
        "## Artifacts",
        "",
        f"- Manifest: `{manifest_path}`",
        f"- Receiver IQ and recovered contributions: `{manifest_path.parent}`",
        "- Path-level channel artifacts are recorded under the `artifacts` subdirectory.",
        f"- Gateway allocator preview: `{allocator_preview}`",
        "",
        "The frozen DTUAV dataset is unchanged by this experiment.",
        "",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-a", type=Path, default=DEFAULT_WAVEFORM_A)
    parser.add_argument("--waveform-b", type=Path, default=DEFAULT_WAVEFORM_B)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--generate-matlab", action="store_true",
                        help="run the licensed MATLAB generator before Sionna")
    parser.add_argument("--num-samples", type=int, default=2048)
    parser.add_argument("--pilot-length", type=int, default=256)
    parser.add_argument("--noise-std", type=float, default=1e-7)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--scene-source", type=Path, default=None)
    parser.add_argument("--scene-profile", choices=("munich", "bridge"), default="bridge")
    parser.add_argument("--weather-config", type=Path, default=None,
                        help="optional ITU-R weather JSON passed to the live Sionna runner")
    args = parser.parse_args()

    if args.generate_matlab:
        _run_matlab(args.output)
    waveform_a = args.waveform_a.expanduser().resolve()
    waveform_b = args.waveform_b.expanduser().resolve()
    if not waveform_a.is_file() or not waveform_b.is_file():
        raise FileNotFoundError(
            "Both waveform MAT files are required. Use --generate-matlab or "
            f"provide --waveform-a/--waveform-b. Missing {waveform_a} or {waveform_b}"
        )
    manifest_path = _run_sionna(args, waveform_a, waveform_b)
    report_path = args.report.expanduser().resolve() if args.report else manifest_path.parent / "experiment_report.md"
    command_hint = " ".join(["python", "scripts/run_deeptelecom_real_signal_flow.py"] + sys.argv[1:])
    allocator_preview = _write_allocator_preview(manifest_path)
    _write_report(manifest_path, report_path, command_hint, allocator_preview)
    print(json.dumps({"manifest": str(manifest_path), "report": str(report_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
