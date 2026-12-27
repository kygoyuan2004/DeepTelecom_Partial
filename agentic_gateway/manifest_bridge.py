"""Translate a real signal-channel manifest into gateway allocator state.

The bridge keeps the control plane tied to the exact waveform and channel run.
When a manifest does not contain a measured SINR, it exposes an explicitly
named EVM-derived quality proxy for deterministic task ranking.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .allocator import BaseStationState, GatewayState


def _manifest_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _evm_proxy_db(evm_rms: float) -> float:
    """Convert RMS EVM into a deterministic quality proxy in dB.

    This is not a calibrated SINR measurement. It is a ranking signal used
    only when a manifest has no measured SINR field.
    """
    return float(-20.0 * math.log10(max(float(evm_rms), 1e-12)))


def gateway_state_from_manifest(
    manifest_path: str | Path,
    *,
    gateway_id: str = "gateway-001",
    run_id: str | None = None,
    capabilities: frozenset[str] = frozenset({"record_iq", "estimate_channel", "recover_iq"}),
    estimated_latency_ms: float = 1.0,
    require_live_sionna: bool = True,
    require_independent_mat: bool = True,
) -> tuple[GatewayState, dict[str, Any]]:
    """Build allocator state and provenance from a live experiment manifest.

    Returns a :class:`GatewayState` and a small provenance dictionary. The
    provenance records whether each link quality value came from a measured
    SINR field or the EVM-derived proxy.
    """
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    live_sionna_rt = bool(manifest.get("propagation", {}).get("live_sionna_rt", False))
    independent_mat_files = bool(manifest.get("waveforms", {}).get("independent_mat_files", False))
    if require_live_sionna and not live_sionna_rt:
        raise ValueError("manifest is not marked live_sionna_rt=true")
    if require_independent_mat and not independent_mat_files:
        raise ValueError("manifest does not confirm independent MAT waveforms")
    transmitters = [str(item) for item in manifest.get("scene", {}).get("transmitters", [])]
    receivers = [str(item) for item in manifest.get("scene", {}).get("receivers", [])]
    if not transmitters or not receivers:
        raise ValueError("manifest must contain scene transmitters and receivers")
    metrics: Mapping[str, Any] = manifest.get("metrics", {})
    base_stations: list[BaseStationState] = []
    quality_source: dict[str, dict[str, str]] = {}
    for tx_id in transmitters:
        sinr_by_receiver: dict[str, float] = {}
        latency_by_receiver: dict[str, float] = {}
        quality_source[tx_id] = {}
        for rx_id in receivers:
            source = metrics.get(rx_id, {}).get("sources", {}).get(tx_id, {})
            if "sinr_db" in source:
                sinr_by_receiver[rx_id] = float(source["sinr_db"])
                quality_source[tx_id][rx_id] = "measured_sinr_db"
            elif "evm_rms" in source:
                sinr_by_receiver[rx_id] = _evm_proxy_db(float(source["evm_rms"]))
                quality_source[tx_id][rx_id] = "evm_rms_proxy_db"
            else:
                quality_source[tx_id][rx_id] = "missing"
            latency_by_receiver[rx_id] = float(estimated_latency_ms)
        base_stations.append(BaseStationState(
            base_station_id=tx_id,
            gateway_id=gateway_id,
            capabilities=frozenset(capabilities),
            link_sinr_db=sinr_by_receiver,
            estimated_latency_ms=latency_by_receiver,
        ))
    digest = _manifest_hash(path)
    resolved_run_id = run_id or f"{manifest.get('experiment', 'signal-channel')}-{digest[:12]}"
    state = GatewayState(
        gateway_id=gateway_id,
        base_stations=tuple(base_stations),
        run_id=resolved_run_id,
        signal_channel_manifest_hash=digest,
    )
    provenance = {
        "manifest_path": str(path),
        "manifest_sha256": digest,
        "quality_source": quality_source,
        "live_sionna_rt": live_sionna_rt,
        "independent_mat_files": independent_mat_files,
    }
    return state, provenance
