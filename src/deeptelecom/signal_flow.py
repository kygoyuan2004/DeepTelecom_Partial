# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepTelecom_Partial af1c173, scripts/run_deeptelecom_real_signal_flow.py.
# Changes: immutable platform result, sidecar reports, reservations, no implicit data paths.
"""End-to-end local signal flow with a verified control-plane preview."""

from pathlib import Path

from .agentic_gateway import TaskRequest
from .bundle import hash_file
from .scenes import canonical
from .signal_cli import allocate_signal


def _report(package, allocation):
    m = package["manifest"]
    p = m["propagation"]
    rx = m["receiver"]
    s = m["sionna"]
    w = m["waveforms"]
    rows = [
        "# Two-station signal recovery",
        "",
        f"Run ID {package['run_id']}",
        f"Signal receipt SHA-256 {package['signal_sha256']}",
        f"Manifest SHA-256 {package['manifest_sha256']}",
        "",
        "## Propagation and receiver",
        "",
        f"- {s['scene_profile']} at {s['frequency_hz']:g} Hz. Sionna RT {s['version']}, {s['solver_variant']}.",
        f"- Geometric depth {p['max_depth']}. Weather enabled {p['weather_attenuation']}.",
        f"- Two distinct MAT inputs. {w['payload_samples']} complex samples per input at {w['sample_rate_hz']:g} Hz.",
        f"- {rx['kernel']} interpolation. Pilot length {rx['pilot_length']}, guard {rx['guard_samples']} samples.",
        "- The MAT extension and different IQ do not establish LTE conformance or statistical independence.",
        "- EVM refers to payloads with known spreading codes and timing. The raw unspread sum is saved separately.",
        "",
        "| Receiver | Source | Active paths | EVM RMS | NMSE | In-band FIR relative L2 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, r in m["metrics"].items():
        if not r["sources"]:
            rows.append(f"| {name} | {r['reason']} | — | — | — | — |")
        for tx, v in r["sources"].items():
            n = m["artifacts"][name + "/" + tx]["path_count"]
            err = v["fir_inband_relative_l2"]
            score = "—" if err is None else f"{err:.7g}"
            rows.append(f"| {name} | {tx} | {n} | {v['evm_rms']:.7g} | {v['nmse']:.7g} | {score} |")
    plan = allocation["reservation"]
    rows.extend(
        [
            "",
            "## Allocation preview",
            "",
            f"Assigned {len(plan['assignments'])} of 4 requested tasks. Rollback verified {allocation['rollback_verified']}.",
            "Station quality is derived from recovered EVM. No hardware command was dispatched.",
            "Simulated propagation and recovery have no measurement validation.",
            "",
        ]
    )
    return "\n".join(rows)


def run_signal_flow(waveform_a, waveform_b, output_dir, *, report=None, **options):
    """Run the gateway, re-check the result and write a sibling report and reservation preview."""
    from .agentic_gateway.sionna_gateway import run_real_sionna_gateway

    out = Path(output_dir).expanduser()
    report = (
        Path(report).expanduser() if report else out.with_name(out.name + ".experiment_report.md")
    )
    preview = out.with_name(out.name + ".allocator_preview.json")
    if preview.resolve() == report.resolve():
        raise ValueError("choose separate output and report paths")
    for path in (preview, report):
        if (
            path.exists()
            or path.is_symlink()
            or path.resolve().is_relative_to(out.resolve())
            or out.resolve().is_relative_to(path.resolve())
        ):
            raise ValueError("choose unused sidecar paths outside the immutable signal run")
    result = run_real_sionna_gateway(waveform_a, waveform_b, out, **options)
    tasks = [
        TaskRequest(
            f"{action}-{rx}", action, rx, required_capabilities=frozenset({action}), priority=rank
        )
        for action, rank in [("record_iq", 2), ("estimate_channel", 1)]
        for rx in result["metrics"]
    ]
    allocation = allocate_signal(
        out, expected_sha256=result["signal_sha256"], tasks=tasks, require_mat=True
    )
    text = _report(result, allocation)
    report.parent.mkdir(parents=True, exist_ok=True)
    with preview.open("xb") as f:
        f.write(canonical(allocation) + b"\n")
    with report.open("x", encoding="utf8", newline="\n") as f:
        f.write(text)
    return dict(
        status="success",
        run_id=result["run_id"],
        manifest=result["manifest_path"],
        signal_sha256=result["signal_sha256"],
        manifest_sha256=result["manifest_sha256"],
        report=str(report),
        report_sha256=hash_file(report),
        allocator_preview=str(preview),
        allocator_sha256=hash_file(preview),
        rollback_verified=allocation["rollback_verified"],
        metrics=result["metrics"],
    )
