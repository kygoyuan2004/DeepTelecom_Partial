# Adapted from DeepTelecom_Partial af1c173fb434a759eab0b4e1be703936e9784935 (Apache-2.0).
# Modified for identifiable delayed pilots, relative regularization and payload-free reception.
"""Block spreading and channel estimation for synchronous, quasi-static FIR links."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.linalg import hadamard

from ._io import MAX_SAMPLES, MAX_WORK, array, count, identifier, number

MAX_SOURCES = 64
MAX_CHIPS = 8192


def orthogonal_pilots(
    num_sources: int, pilot_length: int, *, seed: int = 0, family: str = "scrambled"
):
    """Walsh rows with optional common chip-wise QPSK scrambling.

    The unscrambled legacy rows are orthogonal at zero lag only. The receiver
    checks the rank of every shifted training design, even with regularization.
    """
    k = count(num_sources, "num_sources", upper=MAX_SOURCES)
    length = count(pilot_length, "pilot_length", k, MAX_CHIPS)
    if length & (length - 1) or family not in ("scrambled", "walsh"):
        raise ValueError("use a power-of-two code length and scrambled or walsh family")
    rng = np.random.default_rng(count(seed, "seed", 0, 2**64 - 1))
    h = hadamard(1 << (k - 1).bit_length(), dtype=np.int8)[:k]
    codes = np.tile(h, (1, length // h.shape[1])) * np.exp(2j * np.pi * rng.random(k))[:, None]
    if family == "scrambled":
        codes *= np.array([1, 1j, -1, -1j])[rng.integers(0, 4, size=length)]
    return {f"bs-{i + 1:03d}": row.copy() for i, row in enumerate(codes)}


def _codes(pilots, ids, *, legacy=False):
    if (
        not isinstance(pilots, Mapping)
        or not 1 <= len(ids) <= MAX_SOURCES
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("distinct source IDs and pilot mapping required")
    for s in ids:
        identifier(s, "source ID")
    if set(pilots) == set(ids):
        rows = [pilots[s] for s in ids]
    elif legacy and list(pilots) == [f"bs-{i + 1:03d}" for i in range(len(ids))]:
        rows = list(pilots.values())
    else:
        raise ValueError("pilot IDs must match sources")
    codes = [array(row, "pilot", dtype=complex, ranks=(1,), limit=MAX_CHIPS) for row in rows]
    if len({len(row) for row in codes}) != 1 or len(codes[0]) < len(ids):
        raise ValueError("require equal pilot lengths at least the source count")
    return np.stack(codes)


def _layout(ids, L, guard, n, lengths):
    guard = count(guard, "guard_samples", 0, MAX_CHIPS)
    n = count(n, "payload_len", upper=MAX_SAMPLES)
    total = (L + guard) * (n + 1)
    if total > MAX_SAMPLES or total * len(ids) > 2 * MAX_SAMPLES:
        raise ValueError("spread frame exceeds sample budget")
    return dict(
        source_ids=ids,
        code_len=L,
        guard_samples=guard,
        block_len=L + guard,
        payload_start=L + guard,
        payload_len=n,
        payload_lengths=lengths,
    )


def build_training_frames(payloads, pilots, *, guard_samples: int = 0, source_ids=None):
    """Emit one known pilot block and one spread block per payload sample.

    The public call returns (frames,layout). The prototype's source_ids form
    additionally returns stacked TX and reference data for its original demo.
    """
    if not isinstance(payloads, Mapping):
        raise ValueError("payloads must be keyed by source")
    ids = list(payloads if source_ids is None else source_ids)
    if set(ids) != set(payloads):
        raise ValueError("payload IDs disagree")
    codes = _codes(pilots, ids, legacy=source_ids is not None)
    vectors = [
        array(payloads[s], "payload", dtype=np.complex64, ranks=(1,), limit=MAX_SAMPLES)
        for s in ids
    ]
    lengths = {s: len(x) for s, x in zip(ids, vectors, strict=True)}
    n = max(lengths.values())
    layout = _layout(ids, codes.shape[1], guard_samples, n, lengths)
    frames = {}
    for s, row, x in zip(ids, codes, vectors, strict=True):
        value = np.zeros((n + 1, layout["block_len"]), dtype=np.complex64)
        with np.errstate(over="ignore", invalid="ignore"):
            value[0, : row.size] = row
            value[1 : 1 + len(x), : row.size] = x[:, None] * row
        if not np.isfinite(value).all():
            raise ValueError("nonfinite coded frame")
        frames[s] = value.ravel()
    if source_ids is not None:
        return dict(
            tx_frames=np.stack(list(frames.values())),
            source_ids=ids,
            layout=layout,
            payloads=np.stack([np.pad(x, (0, n - len(x))) for x in vectors]),
        )
    return frames, layout


def _inverse(design, ridge, name):
    """Reject non-identifiability before applying dimensionless Tikhonov regularization."""
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-7))
    if rank != design.shape[1]:
        raise ValueError(f"unidentifiable {name}: rank {rank} of {design.shape[1]}")
    scale = s[0]
    normalized = s / scale
    weights = normalized / (normalized**2 + ridge * np.mean(normalized**2)) / scale
    return (vh.conj().T * weights) @ u.conj().T, rank, float(s[0] / s[-1])


def pilot_shape(k, L, D):
    """Bound memory and SVD work equally at admission and at recovery."""
    rows, cols = L + D, k * (D + 1)
    if cols > rows or cols > 512 or rows * cols**2 > MAX_WORK:
        raise ValueError(
            "unidentifiable or oversized pilot design, increase chips or reduce delay support"
        )
    return rows, cols


def _pilot_matrix(codes, D):
    k, L = codes.shape
    rows, cols = pilot_shape(k, L, D)
    design = np.zeros((rows, cols), complex)
    for d in range(D + 1):
        design[d : d + L, d :: D + 1] = codes.T
    return design


def _residual(model, observation):
    observed = np.linalg.norm(observation, axis=0)
    delta = np.linalg.norm(model - observation, axis=0)
    return delta / np.maximum(observed, np.finfo(float).eps * np.max(observed, initial=1e-300))


def separate_and_recover(
    received,
    frames=None,
    pilots=None,
    *,
    layout=None,
    max_delay_samples: int = 0,
    ridge: float = 1e-8,
    source_ids=None,
):
    """Estimate FIRs from one preamble and despread payload blocks using only RX data.

    Pass pilots and layout. The historical three-argument form accepts a frame
    mapping for API compatibility and never reads its values. A stationary,
    synchronous channel with memory <= guard_samples is assumed.
    """
    y = array(received, "received", dtype=complex, ranks=(1,), limit=MAX_SAMPLES + MAX_CHIPS)
    D = count(max_delay_samples, "max_delay_samples", 0, MAX_CHIPS)
    ridge = number(ridge, "ridge", nonnegative=True)
    if pilots is None:
        pilots = frames
    if layout is None:
        if source_ids is None or D:
            raise ValueError("layout is required for delayed or non-legacy frames")
        ids = list(source_ids)
        codes = _codes(pilots, ids, legacy=source_ids is not None)
        L = codes.shape[1]
        if y.size % L:
            raise ValueError("truncated pilot frame")
        n = y.size // L - 1
        layout = _layout(ids, L, 0, n, dict.fromkeys(ids, n))
    if not isinstance(layout, Mapping):
        raise ValueError("invalid layout")
    ids = list(layout.get("source_ids", []))
    if source_ids is not None and list(source_ids) != ids:
        raise ValueError("source order disagrees with layout")
    codes = _codes(pilots, ids, legacy=source_ids is not None)
    L = codes.shape[1]
    full = layout.get("payload_len")
    sizes = layout.get("payload_lengths", dict.fromkeys(ids, full))
    expected = _layout(ids, L, layout.get("guard_samples"), full, sizes)
    if any(layout.get(key) != expected[key] for key in ("code_len", "block_len", "payload_start")):
        raise ValueError("inconsistent frame layout")
    if (
        not isinstance(sizes, Mapping)
        or set(sizes) != set(ids)
        or max(count(n, "payload length", upper=full) for n in sizes.values()) != full
    ):
        raise ValueError("inconsistent payload lengths")
    guard = expected["guard_samples"]
    if D > guard:
        raise ValueError("guard_samples must cover maximum delay")
    required = (full + 1) * expected["block_len"]
    if len(y) < required or len(y) > required + D:
        raise ValueError("truncated or misaligned received frame")
    if not np.any(y[: L + D]):
        raise ValueError("silent pilot window")
    design = _pilot_matrix(codes, D)
    solve, rank, condition = _inverse(design, ridge, "pilot design")
    obs = y[: L + D]
    coeff = solve @ obs
    taps = coeff.reshape(len(ids), D + 1)
    signatures = np.stack([np.convolve(row, h) for row, h in zip(codes, taps, strict=True)], axis=1)
    decoder, r2, c2 = _inverse(signatures, ridge, "payload design")
    blocks = y[:required].reshape(full + 1, expected["block_len"])[1:, : L + D].T
    estimates = decoder @ blocks
    residuals = _residual(signatures @ estimates, blocks)
    values = array(estimates, "estimated IQ", dtype=np.complex64)
    estimated = array(taps, "estimated taps", dtype=np.complex64)
    return dict(
        recovered_payloads={s: values[i, : sizes[s]].copy() for i, s in enumerate(ids)},
        payloads=values,
        estimated_taps=dict(zip(ids, estimated, strict=True)),
        pilot_fit_relative_residual=float(_residual(design @ coeff, obs)),
        mean_block_fit_relative_residual=float(residuals.mean()),
        block_fit_relative_residuals=residuals.astype(np.float32),
        source_ids=ids,
        pilot_rank=rank,
        pilot_condition=condition,
        payload_rank=r2,
        payload_condition=c2,
        relative_ridge=ridge,
        assumption="synchronous stationary FIR with guarded spreading",
    )
