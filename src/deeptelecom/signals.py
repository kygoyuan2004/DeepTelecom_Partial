"""Joint signal, propagation and receiver run. Inspired by DeepTelecom_Partial af1c173."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import numpy as np
import yaml

from .batch import generate_batch, verified_shards
from .bundle import hash_file, read
from .config import Loader, SignalConfig, unique, validate
from .joint import _original
from .joint_artifacts import arrays, atomic, compare_arrays, safe_dir
from .records import EXTRAS, record, stamp
from .scenes import canonical, digest
from .signal_fields import axes, metrics, observe
from .signal_inputs import inputs

_FILES = EXTRAS | {
    "request.json",
    "data.npz",
    "signal.json",
    "summary.csv",
    "environment",
    "manifest.json",
    "legacy_summary.json",
    "artifacts",
}
_LIMITS = [
    "Static one-port channels, known timing and orthogonal spreading.",
    "Only the coded stream is demixed. The raw IQ sum is provided separately.",
    "No independent hardware, calibration, synchronization or LTE receiver claim.",
]


def parse_signal(raw, *, is_json=False):
    if len(raw) > 2_000_000:
        raise ValueError("signal config exceeds 2 MB")
    text = raw.decode("utf-8-sig")
    data = json.loads(text, object_pairs_hook=unique) if is_json else yaml.load(text, Loader=Loader)
    c = SignalConfig.model_validate(data)
    c._original, c._format = raw, "json" if is_json else "yaml"
    return c


def load_signal(path):
    p = Path(path)
    with p.open("rb") as f:
        return parse_signal(f.read(2_000_001), is_json=p.suffix.lower() == ".json")


def _request(config):
    if not isinstance(config, SignalConfig):
        raise ValueError("expected SignalConfig")
    c = SignalConfig.model_validate(config.model_dump())
    if config._original is not None:
        if config._format not in ("yaml", "json"):
            raise ValueError("unknown signal input type")
        original = parse_signal(config._original, is_json=config._format == "json")
        if original.waveforms and original.waveforms != c.waveforms:
            raise ValueError("replace existing IQ via bind_waveforms before exporting")
        c._original, c._format = config._original, config._format
    if len(canonical(c.model_dump())) >= 2_000_000:
        raise ValueError("resolved signal configuration too large")
    return c


def validate_signal(config, *, local_scene=None, execution=False):
    c = _request(config)
    q = c.channel
    if (
        q.solver.backend != "sionna"
        or q.solver.device not in ("cpu", "gpu")
        or q.antenna.rows * q.antenna.columns * q.rx_array.rows * q.rx_array.columns != 1
    ):
        raise ValueError("select a static single-port Sionna RT channel with explicit device")
    if any(any(n.velocity_m_s) for n in [*q.transmitters, *q.receivers]):
        raise ValueError("a static IQ solve cannot discard motion or Doppler")
    if not {"paths", "cir", "cfr"} <= set(q.outputs):
        raise ValueError("path-resolved signal runs require paths, cir and cfr")
    if c.kernel == "linear" and c.half_width != 12:
        raise ValueError("half_width is only used with the sinc kernel")
    if c.kernel == "sinc" and 2 * c.half_width > c.delay_limit:
        raise ValueError("sinc support exceeds delay limit")
    if q.radio.sample_rate_hz < 1 or q.radio.bandwidth_hz < 1:
        raise ValueError("signal rates must be at least 1 Hz")
    ntx, nrx = len(q.transmitters), len(q.receivers)
    if not 1 <= ntx <= 4 or not 1 <= nrx <= 8 or ntx > c.pilot_length:
        raise ValueError("signal run requires one to four sources and one to eight receivers")
    minimum = 2 * c.half_width if c.kernel == "sinc" else 0
    from .signal_channel.separation import pilot_shape

    pilot_shape(ntx, c.pilot_length, minimum)
    if c.guard_samples is not None and c.guard_samples < minimum:
        raise ValueError("guard cannot contain the interpolation kernel")
    report = validate(q, local_scene=local_scene, execution=execution)
    guard = max(c.delay_limit + 4, 8) if c.guard_samples is None else c.guard_samples
    width = c.pilot_length + guard
    chips = (c.payload_samples + 1) * width
    channels = ntx * nrx
    projected = (
        16 * (chips + c.delay_limit) * (ntx + 2 * nrx + channels)
        + 16 * channels * (2048 + 3 * c.payload_samples)
        + 4_000_000
    )
    if (
        chips > 2_000_000
        or projected > 512 * 2**20
        or c.pilot_length * (1 + c.delay_limit) * ntx > 500000
    ):
        raise ValueError("signal response exceeds chip, training or memory budget")
    inputs(c)
    return dict(
        schema_id="deeptelecom-signal-budget-v1",
        device=q.solver.device,
        stations=ntx,
        receivers=nrx,
        frames=1,
        rays=report["rays"],
        estimated_bytes=projected,
        max_coded_samples=chips,
        payload_samples=c.payload_samples,
        sample_rate_hz=q.radio.sample_rate_hz,
        frequency_hz=q.radio.frequency_hz,
        source="bound-iq" if c.waveforms else "qpsk",
        physical_validation="unvalidated",
    )


def _match(saved, actual):
    if isinstance(actual, dict):
        return (
            isinstance(saved, dict)
            and saved.keys() == actual.keys()
            and all(_match(saved[k], v) for k, v in actual.items())
        )
    if isinstance(actual, list):
        return (
            isinstance(saved, list)
            and len(saved) == len(actual)
            and all(_match(x, y) for x, y in zip(saved, actual, strict=True))
        )
    if isinstance(actual, float):
        return (
            type(saved) is float
            and np.isfinite(saved)
            and np.isclose(actual, saved, atol=1e-13, rtol=2e-7)
        )
    return type(saved) is type(actual) and saved == actual


def _artifact(path, values, verify):
    if verify:
        try:
            with ZipFile(path) as archive:
                names = archive.namelist()
                if (
                    len(names) != len(values)
                    or set(names) != {k + ".npy" for k in values}
                    or any(
                        archive.getinfo(k + ".npy").file_size > v.nbytes + 16384
                        for k, v in values.items()
                    )
                ):
                    raise ValueError("unexpected signal channel archive")
            with np.load(path, allow_pickle=False) as z:
                for k, v in values.items():
                    a = z[k]
                    if (
                        a.shape != v.shape
                        or a.dtype != v.dtype
                        or not (
                            np.allclose(a, v, rtol=2e-10, atol=1e-15)
                            if v.dtype.kind in "fc"
                            else np.array_equal(a, v)
                        )
                    ):
                        raise ValueError("changed signal channel artifact " + k)
        except BadZipFile as e:
            raise ValueError("invalid signal channel archive") from e
    else:
        atomic(path, lambda stream: np.savez_compressed(stream, **values))


def _v0(c, path, b, d, records, source_info, rows, layout, verify):
    q = c.channel
    txs = [tx.name for tx in q.transmitters]
    rxs = [rx.name for rx in q.receivers]
    links, artifacts = {}, {}
    names = []
    if not verify:
        (path / "artifacts").mkdir()
    for j, rx in enumerate(rxs):
        for i, tx in enumerate(txs):
            label = rx + "/" + tx
            name = f"rx{j:03}_tx{i:03}.npz"
            names.append(name)
            file = path / "artifacts" / name
            values = records[(rx, tx)]
            _artifact(file, values, verify)
            delays = values["path_delays_s"]
            loss = values["pathloss_db"]
            links[label] = [
                dict(pathloss_db=float(pl), delay_s=float(tau))
                for pl, tau in zip(loss, delays, strict=True)
            ]
            artifacts[label] = dict(
                path="artifacts/" + name,
                sha256=hash_file(file),
                path_count=len(loss),
                max_delay_samples=int(np.ceil(delays.max(initial=0) * q.radio.sample_rate_hz)),
                cfr_shape=list(values["cfr"].shape),
                pathloss_db=loss.tolist(),
            )
    safe_dir(path / "artifacts", names, complete=True)
    enabled = q.weather.enabled
    runtime = b.manifest["environment"]
    receiver = dict(
        pilot_length=c.pilot_length,
        guard_samples=layout["guard_samples"],
        max_delay_samples=d["taps"].shape[-1] - 1,
        noise_std=c.noise_std,
        kernel=c.kernel,
        alignment_delay_samples=c.half_width if c.kernel == "sinc" else 0,
        training="common_scrambled_walsh",
        recovery="coded payload block LS",
    )
    live = dict(
        schema_version="deeptelecom-signal-channel-v0",
        experiment="deeptelecom-platform-signal-v1",
        physical_validation="unvalidated",
        waveforms=source_info,
        sionna=dict(
            frequency_hz=q.radio.frequency_hz,
            scene_profile=q.scene.id,
            solver_variant="cuda_ad_mono_polarized"
            if runtime["device"] == "cuda"
            else "llvm_ad_mono_polarized",
            seed=q.seed,
            weather=q.weather.model_dump(),
            version=runtime["dependencies"]["sionna-rt"],
            path_shapes=dict(
                coefficients=[*b.data["cir"].shape, 1], delays=list(b.data["tau_s"].shape)
            ),
        ),
        propagation=dict(
            backend="sionna.rt.PathSolver",
            live_sionna_rt=True,
            pathloss_db=True,
            path_resolved_cir=True,
            cir_to_cfr=True,
            max_depth=q.solver.max_depth,
            weather_attenuation=enabled,
        ),
        scene=dict(transmitters=txs, receivers=rxs, assets=b.manifest["scene"]),
        receiver=receiver,
        artifacts=artifacts,
        metrics=rows,
        limitations=_LIMITS,
        environment_sha256=hash_file(path / "environment/00000/run_manifest.json"),
        data_sha256=hash_file(path / "data.npz"),
    )
    # Published draft expects a list of metrics. The live runner expects an object.
    flat = dict(
        schema_version=live["schema_version"],
        backend="sionna.rt.PathSolver",
        seed=q.seed,
        base_stations=txs,
        receivers=rxs,
        sample_rate_hz=q.radio.sample_rate_hz,
        links=links,
        layout=layout,
        metrics=[dict(receiver=rx, **row) for rx, row in rows.items()],
        limitations=_LIMITS,
        physical_validation="unvalidated",
    )
    for name, doc in [("manifest.json", live), ("legacy_summary.json", flat)]:
        _persist(path / name, canonical(doc) + b"\n", verify)
    return receiver


def _persist(path, value, verify):
    if verify:
        if path.read_bytes() != value:
            raise ValueError("changed signal output " + path.name)
    else:
        atomic(path, lambda stream: stream.write(value))


def _csv(rows):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ["rx", "tx", "status", "evm_rms", "nmse", "tap_relative_l2", "fir_inband_relative_l2"]
    )
    for rx, row in rows.items():
        if row["status"] != "ok":
            w.writerow([rx, "", row["reason"], "", "", "", ""])
        for tx, v in row["sources"].items():
            w.writerow(
                [
                    rx,
                    tx,
                    "ok",
                    *(
                        v[k]
                        for k in ("evm_rms", "nmse", "tap_relative_l2", "fir_inband_relative_l2")
                    ),
                ]
            )
    return buf.getvalue().encode()


def _evaluate(path, c, budget, *, start=None, old=None):
    verify = old is not None
    expected = digest(canonical(c.channel.model_dump()))
    [(b, receipt)] = list(verified_shards(path / "environment", [expected]))
    env = b.manifest["environment"]
    if (
        env["device"] != ("cuda" if c.channel.solver.device == "gpu" else "cpu")
        or env["dependencies"]["sionna-rt"] != "2.2.1"
        or b.manifest["cache"]
    ):
        raise ValueError("signal run needs a fresh pinned Sionna channel")
    budget["assets"] = b.manifest["scene"]
    d, records, waves, diagnostics, layout = observe(c, b.data)
    data = path / "data.npz"
    if verify:
        if hash_file(data) != old["data_sha256"]:
            raise ValueError("changed signal arrays")
        d = compare_arrays(data, d, rtol=2e-6, atol=1e-14)
    else:
        arrays(data, d)
    rows = metrics(c, d, diagnostics)
    if verify:
        if not _match(old["metrics"], rows) or not _match(old["waveforms"], waves):
            raise ValueError("inconsistent recovery metrics or waveform metadata")
        rows = {k: old["metrics"][k] for k in rows}
        for row in rows.values():
            row["sources"] = {
                tx.name: row["sources"][tx.name]
                for tx in c.channel.transmitters
                if tx.name in row["sources"]
            }
        waves = old["waveforms"]
    _persist(path / "summary.csv", _csv(rows), verify)
    receiver = _v0(c, path, b, d, records, waves, rows, layout, verify)
    info = (
        stamp(start) if not verify else {k: old[k] for k in ("run_id", "created_utc", "elapsed_s")}
    )
    meta = dict(
        schema_id="deeptelecom-signal-result-v1",
        physical_validation="unvalidated",
        status="complete",
        request_sha256=hash_file(path / "request.json"),
        data_sha256=hash_file(data),
        summary_sha256=hash_file(path / "summary.csv"),
        signal_manifest_sha256=hash_file(path / "manifest.json"),
        budget=budget,
        runtime=env,
        environment=[receipt],
        axes=axes(),
        receiver=receiver,
        metrics=rows,
        waveforms=waves,
        limitations=_LIMITS,
        **info,
    )
    return record(path, c, meta, {"data.npz": d}, joint=True, verify=verify), d


def generate_signal(config, out, *, local_scene=None):
    """Resolve a single verified channel and use it for both signal experiments."""
    start = time.perf_counter()
    c = _request(config)
    dest = Path(out)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    budget = validate_signal(c, local_scene=local_scene, execution=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".dt-iq-") as tmp:
        path = Path(tmp) / "result"
        path.mkdir()
        _persist(path / "request.json", canonical(c.model_dump()) + b"\n", False)
        for name, raw in _original(c).items():
            _persist(path / name, raw, False)
        generate_batch([c.channel], path / "environment", local_scene=local_scene)
        receipt, _ = _evaluate(path, c, budget, start=start)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        path.rename(dest)
    return receipt


def _saved(path, expected_sha256):
    path = Path(path)
    safe_dir(path, _FILES | {"original.yaml", "original.json"})
    if expected_sha256 is not None and hash_file(path / "signal.json") != expected_sha256:
        raise ValueError("unexpected signal receipt digest")
    c = load_signal(path / "request.json")
    for fmt in ("json", "yaml"):
        source = path / ("original." + fmt)
        if source.is_file():
            original = load_signal(source)
            c._original, c._format = original._original, fmt
            break
    safe_dir(path, _FILES | set(_original(c)), complete=True)
    if (path / "request.json").read_bytes() != canonical(c.model_dump()) + b"\n":
        raise ValueError("noncanonical signal request")
    old = read(path / "signal.json")
    local = (
        SimpleNamespace(digest=c.channel.scene.asset_sha256)
        if c.channel.scene.id == "local"
        else None
    )
    budget = validate_signal(c, local_scene=local)
    return c, _evaluate(path, c, budget, old=old)


def verify_signal(path, *, expected_sha256=None):
    return _saved(path, expected_sha256)[1][0]


def diagnose_signal(path, *, expected_sha256=None):
    """Retain both the full frame and active-chip reference powers."""
    from .signal_fields import diagnostics

    c, (meta, d) = _saved(path, expected_sha256)
    report = diagnostics(c, d)
    saved = (Path(path) / "manifest.json").read_bytes()
    if digest(saved) != meta["signal_manifest_sha256"]:
        raise ValueError("changed signal manifest")
    manifest = json.loads(saved)
    report.update(
        run_id=meta["run_id"],
        manifest_sha256=meta["signal_manifest_sha256"],
        active_paths=sum(row["path_count"] for row in manifest["artifacts"].values()),
    )
    return report


def load_signal_data(path, *, expected_sha256=None):
    return _saved(path, expected_sha256)[1][1]


def replay_signal(path, out, *, local_scene=None, expected_sha256=None):
    c, _ = _saved(path, expected_sha256)
    return generate_signal(c, out, local_scene=local_scene)
