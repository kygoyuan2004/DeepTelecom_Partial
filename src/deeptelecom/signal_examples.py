# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepTelecom_Partial af1c173, run_demo, run_rfgpt_waveform_demo,
# run_sionna_artifact_e2e. One driver, explicit inputs and no live propagation claim.
"""Small, deterministic signal examples. Use signal flow for live dual-MAT simulation."""

import math
from pathlib import Path

import numpy as np

from . import signal_channel as sc
from .bundle import hash_file
from .scenes import canonical

_TAPS = [
    [0.72 + 0.16j, 0.13 - 0.04j],
    [-0.31 + 0.42j, 0.08 + 0.05j],
    [0.43 - 0.25j, 0.09 + 0.11j],
    [0.26 + 0.30j, -0.07 + 0.08j],
]
_LOSSES = [[4.0, 11.0], [6.5, 13.0], [5.0, 12.0], [7.5, 14.0]]
_DELAYS = [[2, 5], [1, 4], [3, 6], [2, 7]]


def _fixture(kind, root, fs, tx, rx, k):
    delays = np.asarray(_DELAYS[k]) / fs
    loss = None
    gains = np.asarray(_TAPS[k])
    if kind == "artifact":
        loss = np.asarray(_LOSSES[k])
        gains = sc.pathloss_db_to_gain(loss, phase_rad=[0.15 * k, -0.4 + 0.08 * k])
    a = sc.artifact_from_cir(
        gains,
        delays,
        sample_rate_hz=fs,
        tx_id=tx,
        rx_id=rx,
        pathloss_db=loss,
        metadata={"fixture": True},
    )
    grid = np.fft.fftshift(np.fft.fftfreq(256, d=1 / fs))
    a.frequencies_hz = grid
    a.cfr = sc.cir_to_cfr(gains, delays, grid)
    rec = dict(
        path_delays_s=delays.tolist(), dc_abs=float(abs(a.cfr[128])), cfr_shape=list(a.cfr.shape)
    )
    if kind == "artifact":
        p = root / "artifacts" / f"{rx}__{tx}.npz"
        sc.save_sionna_artifact(p, a)
        replay = sc.load_sionna_artifact(p, tx_id=tx, rx_id=rx, sample_rate_hz=fs)
        csi = sc.artifact_from_csi(np.full(256, sum(gains)), sample_rate_hz=fs, tx_id=tx, rx_id=rx)
        rec.update(
            path=p.relative_to(root).as_posix(),
            sha256=hash_file(p),
            csi_samples=int(csi.path_gains.size),
        )
        a = replay
    return a.channel(), rec


def _flat(scene):
    for name in ("rx_rooftop", "rx_street"):
        for j, g in enumerate([0.85 + 0.10j, -0.35 + 0.42j, 0.18 - 0.55j], 1):
            scene.add_link(name, f"bs-{j:03d}", sc.TimeVaryingFlatChannel(np.array([g]), 1e6))


def run_example(kind, out, *, mat=None, key=None, num_samples=None, noise_std=None):
    """Reproduce the upstream smoke, multipath or path/CSI fixture, without private defaults."""
    flat = kind == "qpsk"
    if kind not in {"qpsk", "mat", "artifact"} or flat != (mat is None) or (flat and key):
        raise ValueError("use --mat only and always for mat and artifact demos")
    n = (128 if flat else 256) if num_samples is None else num_samples
    noise = (1e-4 if flat else 2e-4) if noise_std is None else noise_std
    if type(n) is not int or not 1 <= n <= 8192 or not math.isfinite(noise) or noise < 0:
        raise ValueError("unexpected sample count or receiver noise")
    root = Path(out)
    scene = sc.MultiBaseStationScene()
    records = {}
    if flat:
        fs = 1e6
        payloads = {
            f"bs-{i + 1:03d}": sc.qpsk_waveform(
                n, samples_per_symbol=1, sample_rate_hz=fs, seed=11 + i
            ).as_1d()
            for i in range(3)
        }
        _flat(scene)
        source = dict(seeds=[11, 12, 13], type="qpsk")
        link = sc.LinkChannel(sample_rate_hz=fs)
        link.paths.append(sc.ChannelPath(gain=0.2 - 0.1j, delay_samples=3))
        source["multipath_samples"] = len(link.propagate(payloads["bs-001"]))
    else:
        mat = Path(mat)
        if mat.suffix.lower() != ".mat" or not mat.is_file() or mat.stat().st_size > 128 * 2**20:
            raise ValueError("supply a MAT file of at most 128 MiB")
        src = hash_file(mat)
        waveform = sc.load_waveform(mat, tx_id="bs-001", **({"key": key} if key else {}))
        x = waveform.as_1d()[:n]
        if x.size < n or not np.any(x) or hash_file(mat) != src:
            raise ValueError("short, zero or changed MAT input")
        fs = waveform.sample_rate_hz
        payloads = {"bs-001": x, "bs-002": (x * np.exp(0.73j)).astype(np.complex64)}
        source = dict(sha256=src, type="one_mat_plus_phase_copy", phase_rad=0.73)
    root.mkdir(parents=True)
    if not flat:
        if kind == "artifact":
            (root / "artifacts").mkdir()
        for j, rx in enumerate(["point-001", "point-002"]):
            for i, tx in enumerate(payloads):
                link, rec = _fixture(kind, root, fs, tx, rx, j * 2 + i)
                scene.add_link(rx, tx, link)
                records[rx + "/" + tx] = rec
    pilots = sc.orthogonal_pilots(
        len(payloads), {"qpsk": 16, "mat": 32, "artifact": 64}[kind], seed=7 if flat else 17
    )
    frames, layout = sc.build_training_frames(payloads, pilots, guard_samples=8)
    y, parts = scene.propagate(
        frames, noise_std=noise, seed=0 if flat else 22, return_contributions=True
    )
    summary = dict(
        schema_id="deeptelecom-signal-example-v1",
        source=source,
        mode=kind,
        physical_validation="unvalidated",
        live_sionna_rt=False,
        independent_mat_files=False,
        kernel="linear",
        noise_std=noise,
        payload_samples=n,
        sample_rate_hz=fs,
        links=records,
        receivers={},
    )
    for name, iq in y.items():
        res = sc.separate_and_recover(
            iq,
            pilots=pilots,
            layout=layout,
            max_delay_samples=0 if flat else 8,
            ridge=1e-8 if flat else 1e-6,
        )
        record = dict(received_samples=len(iq), pilot_rank=int(res["pilot_rank"]), metrics={})
        arrays = {"rx_iq": iq, "sample_rate_hz": np.asarray(fs)}
        for tx, x in payloads.items():
            est = res["recovered_payloads"][tx]
            delta = est - x
            evm = float(np.linalg.norm(delta.astype(complex)) / np.linalg.norm(x.astype(complex)))
            record["metrics"][tx] = dict(
                nmse=evm**2, evm_rms=evm, max_error=float(np.max(abs(delta)))
            )
            arrays.update(
                {f"recovered__{tx}": est, f"truth__{tx}": x, f"contribution__{tx}": parts[name][tx]}
            )
        with (root / (name + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        record["sha256"] = hash_file(root / (name + ".npz"))
        summary["receivers"][name] = record
    with (root / "manifest.json").open("xb") as stream:
        stream.write(canonical(summary) + b"\n")
    return summary
