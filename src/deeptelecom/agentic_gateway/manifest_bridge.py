# SPDX-License-Identifier: Apache-2.0
# Adapted from kygoyuan2004/DeepTelecom_Partial at af1c173fb434a759eab0b4e1be703936e9784935.
# Modified to bind exact input bytes, distinguish proxy scores and reject inconsistent links.
"""Build immutable scheduling state from a signal-channel-v0 manifest."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .allocator import (
    BaseStationState,
    GatewayState,
    _boolean,
    _digest,
    _identifiers,
    _integer,
    _mapping,
    _name,
    _number,
)

_SCHEMA = "deeptelecom-signal-channel-v0"
_CAPABILITIES = frozenset({"record_iq", "estimate_channel", "recover_iq"})
_OVERRIDES = {
    "cpu_load",
    "queue_depth",
    "battery_fraction",
    "capabilities",
    "estimated_latency_ms",
    "available",
    "max_queue_depth",
}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest field {key}")
        result[key] = value
    return result


def _float(value):
    return _number(float(value), "finite JSON number")


def _read(path, expected):
    # Decode and hash exactly the same bytes even if a path changes concurrently.
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != _digest(expected, "expected manifest"):
        raise ValueError("unexpected signal-channel manifest digest")
    try:
        obj = json.loads(
            raw.decode("utf8"), object_pairs_hook=_object, parse_constant=_float, parse_float=_float
        )
    except RecursionError as e:
        raise ValueError("manifest is nested too deeply") from e
    manifest = _mapping(obj, "manifest")
    if manifest.get("schema_version", _SCHEMA) != _SCHEMA:
        raise ValueError("unsupported signal-channel schema_version")
    return manifest, digest


def _waveforms(waveforms, tx_ids, independent, require_hashes):
    if (
        "sample_rate_hz" in waveforms
        and _number(waveforms["sample_rate_hz"], "sample_rate_hz") <= 0
    ):
        raise ValueError("sample_rate_hz must be positive")
    if "payload_samples" in waveforms:
        _integer(waveforms["payload_samples"], "payload_samples", 1)
    if not require_hashes and not tx_ids.intersection(waveforms):
        # Original minimal manifests had flags only. Never turn these into proof.
        return {}
    hashes = {}
    paths = set()
    for tx in sorted(tx_ids):
        row = _mapping(waveforms.get(tx), f"waveforms.{tx}")
        if independent and "path" in row:
            file_id = _name(row["path"], "waveform path")
            if file_id in paths:
                raise ValueError("duplicate independent MAT path")
            paths.add(file_id)
        hashes[tx] = {k: _digest(row.get(k), k) for k in ("sha256", "sha256_samples")}
    if independent:
        for field in ("sha256", "sha256_samples"):
            if len({row[field] for row in hashes.values()}) != len(tx_ids):
                raise ValueError(f"independent waveforms have duplicate {field}")
    return hashes


def _evm_proxy_db(evm_rms):
    # RMS EVM is a linear amplitude ratio, e.g. 0.01 for one percent.
    return -20 * math.log10(max(_number(evm_rms, "evm_rms", 0), 1e-12))


def _available(row):
    status = row.get("status", "ok")
    if status not in ("ok", "available", "unavailable"):
        raise ValueError("unknown receiver or source status")
    available = status != "unavailable"
    for key in ("available", "linked"):
        if key in row:
            value = _boolean(row[key], key)
            if ("status" in row and available != value) or (
                key == "linked" and "available" in row and available != value
            ):
                raise ValueError("inconsistent link availability")
            available = value
    return available


def _quality(source, rx_available):
    available = _available(source) and rx_available
    if not available and source.keys() & {"sinr_db", "nmse", "evm_rms"}:
        raise ValueError("unavailable link cannot supply quality metrics")
    if (
        source.get("evm_rms_unit", "ratio") not in ("ratio", "linear")
        or (source.get("sinr_unit", "dB") != "dB")
        or source.keys() & {"evm_percent", "evm_rms_percent", "sinr_linear"}
    ):
        raise ValueError("quality units must be linear RMS EVM or SINR in dB")
    nmse = None
    if "nmse" in source:
        nmse = _number(source["nmse"], "nmse", 0)
    if "evm_rms" in source:
        evm = _number(source["evm_rms"], "evm_rms", 0)
        if nmse is not None and not math.isclose(math.sqrt(nmse), evm, rel_tol=1e-6):
            raise ValueError("evm_rms inconsistent with linear nmse")
    if "sinr_db" in source:
        return _number(source["sinr_db"], "sinr_db"), "reported_sinr_db"
    if "evm_rms" in source:
        return _evm_proxy_db(evm), "evm_rms_proxy_db"
    return None, "missing"


def _links(metrics, tx_ids, rx_ids):
    if not metrics.keys() <= rx_ids:
        raise ValueError("metrics contain unknown receiver")
    values = {tx: {} for tx in sorted(tx_ids)}
    sources = {tx: {} for tx in sorted(tx_ids)}
    for rx in sorted(rx_ids):
        row = _mapping(metrics.get(rx, {}), f"metrics.{rx}")
        available = _available(row)
        channels = _mapping(row.get("sources", {}), f"metrics.{rx}.sources")
        if not channels.keys() <= tx_ids:
            raise ValueError("metrics contain unknown transmitter")
        for tx in values:
            src = _mapping(channels.get(tx, {}), f"source.{tx}")
            quality, source = _quality(src, available)
            if quality is not None:
                values[tx][rx] = quality
            sources[tx][rx] = source
    return values, sources


def gateway_state_from_manifest(
    manifest_path: str | Path,
    *,
    gateway_id: str = "gateway-001",
    run_id: str | None = None,
    capabilities: frozenset[str] = _CAPABILITIES,
    estimated_latency_ms: float = 1.0,
    require_live_sionna: bool = True,
    require_independent_mat: bool = True,
    expected_sha256: str | None = None,
    station_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    require_waveform_hashes: bool = False,
) -> tuple[GatewayState, dict[str, Any]]:
    """Read declared signal evidence without opening any file named by the JSON.

    A caller-supplied digest binds bytes, not external authenticity. Live Sionna
    and independent MAT are claims checked here, not measurements. Host load,
    capabilities and latency estimates must come from the trusted caller.
    """
    for key, val in (
        ("require_live_sionna", require_live_sionna),
        ("require_independent_mat", require_independent_mat),
        ("require_waveform_hashes", require_waveform_hashes),
    ):
        _boolean(val, key)
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest, digest = _read(path, expected_sha256)
    propagation = _mapping(manifest.get("propagation", {}), "propagation")
    waveforms = _mapping(manifest.get("waveforms", {}), "waveforms")
    live = _boolean(propagation.get("live_sionna_rt", False), "live_sionna_rt")
    independent = _boolean(waveforms.get("independent_mat_files", False), "independent_mat_files")
    if require_live_sionna and not live:
        raise ValueError("manifest is not marked live_sionna_rt=true")
    if require_independent_mat and not independent:
        raise ValueError("manifest does not confirm independent MAT waveforms")
    for record in (manifest, propagation):
        if "status" in record and _name(record["status"], "status").lower() not in (
            "complete",
            "completed",
            "pass",
            "success",
            "succeeded",
            "ok",
            "verified",
        ):
            raise ValueError("incomplete signal-channel status")
    if (
        live
        and "backend" in propagation
        and _name(propagation["backend"], "backend").lower()
        not in ("sionna.rt.pathsolver", "sionna", "sionna-rt", "sionna.rt")
    ):
        raise ValueError("live_sionna_rt contradicts declared backend")
    scene = _mapping(manifest.get("scene", {}), "scene")
    tx_ids = _identifiers(scene.get("transmitters"), "transmitters")
    rx_ids = _identifiers(scene.get("receivers"), "receivers")
    if not tx_ids or not rx_ids:
        raise ValueError("scene must contain transmitters and receivers")
    hashes = _waveforms(waveforms, tx_ids, independent, require_waveform_hashes)
    values, sources = _links(_mapping(manifest.get("metrics", {}), "metrics"), tx_ids, rx_ids)
    capabilities = _identifiers(capabilities, "capabilities")
    latency = _number(estimated_latency_ms, "estimated_latency_ms", 0)
    overrides = (
        {} if station_overrides is None else _mapping(station_overrides, "station_overrides")
    )
    if not overrides.keys() <= tx_ids:
        raise ValueError("station_overrides contain unknown transmitter")
    stations = []
    for tx in sorted(tx_ids):
        settings = _mapping(overrides.get(tx, {}), "station override")
        if not settings.keys() <= _OVERRIDES:
            raise ValueError("unauthorized station override")
        settings.setdefault("capabilities", capabilities)
        settings.setdefault("estimated_latency_ms", {rx: latency for rx in sorted(rx_ids)})
        times = _mapping(settings["estimated_latency_ms"], "estimated_latency_ms")
        if not times.keys() <= rx_ids:
            raise ValueError("unknown latency receiver")
        stations.append(
            BaseStationState(
                base_station_id=tx,
                gateway_id=gateway_id,
                link_sinr_db=values[tx],
                quality_source={rx: sources[tx][rx] for rx in values[tx]},
                **settings,
            )
        )
    experiment = _name(manifest.get("experiment", "signal-channel"), "experiment")
    state = GatewayState(
        gateway_id=gateway_id,
        base_stations=tuple(stations),
        run_id=f"{experiment}-{digest[:12]}" if run_id is None else run_id,
        signal_channel_manifest_hash=digest,
        manifest_pinned=expected_sha256 is not None,
    )
    return state, dict(
        manifest_path=str(path),
        manifest_sha256=digest,
        quality_source=sources,
        live_sionna_rt=live,
        independent_mat_files=independent,
        manifest_pinned=state.manifest_pinned,
        waveform_hashes=hashes,
        waveform_evidence="declared_hashes" if hashes else "declared_flags_only",
        state_sha256=state.state_sha256,
        physical_validation="unvalidated",
    )
