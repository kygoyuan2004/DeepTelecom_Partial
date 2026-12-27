"""Pilot/code based multi-path separation for the first communication slice."""
from __future__ import annotations

from typing import Any, Mapping
import numpy as np


def orthogonal_pilots(num_sources: int, pilot_length: int, *, seed: int = 0) -> dict[str, np.ndarray]:
    """Return deterministic BPSK Walsh pilots keyed by ``bs-001`` IDs."""
    k, length = int(num_sources), int(pilot_length)
    if k <= 0 or length <= 0 or k > length or length & (length - 1):
        raise ValueError("pilot_length must be a power of two and at least num_sources")
    hadamard = np.asarray([[1.0]], dtype=np.float64)
    while hadamard.shape[0] < length:
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
    rng = np.random.default_rng(int(seed))
    phase = np.exp(1j * 2 * np.pi * rng.random(k))
    return {f"bs-{idx + 1:03d}": (hadamard[idx] * phase[idx]).astype(np.complex128) for idx in range(k)}


def build_training_frames(payloads: Mapping[str, np.ndarray], pilots: Mapping[str, np.ndarray], *, guard_samples: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Spread each payload sample by a source-specific code with a zero guard."""
    if guard_samples < 0:
        raise ValueError("guard_samples must be nonnegative")
    source_ids = list(payloads)
    if not source_ids or set(source_ids) != set(pilots):
        raise ValueError("payloads and pilots must contain the same non-empty IDs")
    code_len = len(np.asarray(pilots[source_ids[0]]).reshape(-1))
    if code_len == 0 or any(len(np.asarray(pilots[s]).reshape(-1)) != code_len for s in source_ids):
        raise ValueError("all pilots must have the same nonzero length")
    payload_len = max(len(np.asarray(payloads[s]).reshape(-1)) for s in source_ids)
    block_len = code_len + int(guard_samples)
    frames: dict[str, np.ndarray] = {}
    for source_id in source_ids:
        code = np.asarray(pilots[source_id], dtype=np.complex128).reshape(-1)
        payload = np.asarray(payloads[source_id], dtype=np.complex128).reshape(-1)
        body = np.zeros(payload_len * block_len, dtype=np.complex128)
        for idx, value in enumerate(payload):
            start = idx * block_len
            body[start:start + code_len] = value * code
        frames[source_id] = np.concatenate([code, np.zeros(int(guard_samples)), body]).astype(np.complex64)
    return frames, {"source_ids": source_ids, "code_len": code_len, "guard_samples": int(guard_samples),
                    "block_len": block_len, "payload_len": payload_len, "payload_start": code_len + int(guard_samples)}


def _estimate_taps(received: np.ndarray, pilots: Mapping[str, np.ndarray], max_delay_samples: int, ridge: float) -> tuple[list[str], np.ndarray, float]:
    source_ids = list(pilots)
    code_len = len(np.asarray(pilots[source_ids[0]]).reshape(-1))
    window_len = code_len + int(max_delay_samples)
    if len(received) < window_len:
        raise ValueError("received signal is shorter than the pilot estimation window")
    design = np.zeros((window_len, len(source_ids) * (max_delay_samples + 1)), dtype=np.complex128)
    for source_idx, source_id in enumerate(source_ids):
        code = np.asarray(pilots[source_id], dtype=np.complex128).reshape(-1)
        for delay in range(max_delay_samples + 1):
            start = source_idx * (max_delay_samples + 1) + delay
            stop = min(window_len, delay + code_len)
            design[delay:stop, start] = code[:stop - delay]
    y = np.asarray(received[:window_len], dtype=np.complex128)
    gram = design.conj().T @ design + float(ridge) * np.eye(design.shape[1], dtype=np.complex128)
    coeff = np.linalg.solve(gram, design.conj().T @ y)
    residual = float(np.linalg.norm(design @ coeff - y) / max(np.linalg.norm(y), 1e-12))
    return source_ids, coeff.reshape(len(source_ids), max_delay_samples + 1), residual


def separate_and_recover(received: np.ndarray, frames: Mapping[str, np.ndarray], pilots: Mapping[str, np.ndarray], *, layout: Mapping[str, Any], max_delay_samples: int, ridge: float = 1e-8) -> dict[str, Any]:
    """Estimate multi-path taps and recover each source's payload by block LS."""
    y = np.asarray(received, dtype=np.complex128).reshape(-1)
    source_ids, taps, pilot_residual = _estimate_taps(y, pilots, int(max_delay_samples), float(ridge))
    code_len = int(layout["code_len"])
    block_len = int(layout["block_len"])
    payload_start = int(layout["payload_start"])
    payload_len = int(layout["payload_len"])
    recovered = {source_id: np.zeros(payload_len, dtype=np.complex128) for source_id in source_ids}
    residuals = []
    for block_idx in range(payload_len):
        start = payload_start + block_idx * block_len
        stop = start + code_len + int(max_delay_samples)
        if stop > len(y):
            break
        columns = []
        for source_idx, source_id in enumerate(source_ids):
            code = np.asarray(pilots[source_id], dtype=np.complex128).reshape(-1)
            columns.append(np.convolve(code, taps[source_idx], mode="full")[: code_len + int(max_delay_samples)])
        design = np.stack(columns, axis=1)
        segment = y[start:stop]
        gram = design.conj().T @ design + float(ridge) * np.eye(len(source_ids), dtype=np.complex128)
        values = np.linalg.solve(gram, design.conj().T @ segment)
        residuals.append(float(np.linalg.norm(design @ values - segment) / max(np.linalg.norm(segment), 1e-12)))
        for source_idx, source_id in enumerate(source_ids):
            recovered[source_id][block_idx] = values[source_idx]
    return {"recovered_payloads": {key: value.astype(np.complex64) for key, value in recovered.items()},
            "estimated_taps": {key: taps[idx].astype(np.complex64) for idx, key in enumerate(source_ids)},
            "pilot_fit_relative_residual": pilot_residual,
            "mean_block_fit_relative_residual": float(np.mean(residuals)) if residuals else float("nan"),
            "block_fit_relative_residuals": np.asarray(residuals, dtype=np.float32), "source_ids": source_ids}
