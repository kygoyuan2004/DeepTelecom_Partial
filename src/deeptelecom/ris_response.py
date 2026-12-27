"""Select element states once at the carrier and evaluate the same hardware over the band."""

from __future__ import annotations

import numpy as np

from .ris_config import ResponseTable, RISPanel


def quantize(phi: np.ndarray, bits: int) -> np.ndarray:
    """Nearest ideal phase state. Exact half steps use NumPy ties-to-even rounding."""
    if not bits:
        return np.mod(phi, 2 * np.pi)
    step = 2 * np.pi / (2**bits)
    return (np.rint(phi / step) % (2**bits)) * step


def validate_controls(panel: RISPanel, frequencies: np.ndarray) -> None:
    """Check mutually exclusive commands, per-cell maps and passive frequency profiles."""
    p = panel
    for field, mode in (
        ("phase_rad", "fixed"),
        ("direction", "steer"),
        ("gradient_rad", "gradient"),
        ("codebook", "codebook"),
        ("code_index", "codebook"),
        ("state_index", "states"),
    ):
        if (getattr(p, field) is not None) != (p.mode == mode):
            raise ValueError(f"{field} must be supplied only for mode {mode}")
    if p.direction is not None and (
        abs(np.linalg.norm(p.direction) - 1) > 1e-7 or np.dot(p.direction, p.normal) <= 0
    ):
        raise ValueError("steer direction must be a unit vector into the front hemisphere")
    if p.focus_position_m is not None and p.mode != "focus":
        raise ValueError("focus_position_m requires focus mode")
    if p.codebook and p.code_index >= len(p.codebook):
        raise ValueError("codebook index out of range")

    def shape(matrix, label, rows, columns):
        if matrix is not None and (
            len(matrix) != rows or any(len(row) != columns for row in matrix)
        ):
            raise ValueError(f"{label} must have shape [{rows},{columns}]")

    for k in ("phase_rad", "phase_error_rad", "amplitude_scale", "state_index"):
        shape(getattr(p, k), k, p.rows, p.columns)
    for mat in p.codebook or ():
        shape(mat, "codebook phase matrix", p.rows, p.columns)

    table = p.response_table
    if table is None:
        if p.mode == "states":
            raise ValueError("states mode requires response_table")
        return
    if not p.bits:
        raise ValueError("response_table requires bits > 0")
    if not table.source.strip():
        raise ValueError("response_table needs a non-empty source")
    grid = table.frequencies_hz
    if np.any(np.diff(grid) <= 0) or min(frequencies) < grid[0] or max(frequencies) > grid[-1]:
        raise ValueError("response_table frequencies must increase and cover carrier and offsets")
    states = len(table.phase_rad[0])
    if not 2 <= states <= 2**p.bits:
        raise ValueError("response_table state count exceeds bit capacity or is less than two")
    if table.voltage_v is not None and (
        len(table.voltage_v) != states or len(set(table.voltage_v)) != states
    ):
        raise ValueError("voltage_v must contain one distinct voltage per response_table state")
    for k in ("phase_rad", "amplitude"):
        shape(getattr(table, k), "response_table." + k, len(grid), states)
    if p.mode == "states" and np.max(p.state_index) >= states:
        raise ValueError("state_index exceeds table")


def _interpolate(table: ResponseTable, freq: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation of the complex reflection, only inside support."""
    grid = np.asarray(table.frequencies_hz)
    values = np.asarray(table.amplitude) * np.exp(1j * np.asarray(table.phase_rad))
    if len(grid) == 1:
        return np.broadcast_to(values, (len(freq), values.shape[1]))
    i = np.clip(np.searchsorted(grid, freq, side="right") - 1, 0, len(grid) - 2)
    w = ((freq - grid[i]) / (grid[i + 1] - grid[i]))[:, None]
    return (1 - w) * values[i] + w * values[i + 1]


def controls(
    panel: RISPanel,
    frequencies: np.ndarray,
    focus: np.ndarray,
    random: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
) -> dict[str, np.ndarray]:
    """The last queried frequency is always the carrier, even if offsets omit DC."""
    p = panel
    target = focus
    if p.mode == "random":
        target = random
    elif p.mode == "fixed":
        target = np.ravel(p.phase_rad)
    elif p.mode == "gradient":
        target = p.gradient_rad[0] * row + p.gradient_rad[1] * column
    elif p.mode == "codebook":
        target = np.ravel(p.codebook[p.code_index])
    elif p.mode == "off":
        target = np.zeros_like(focus)
    idx = np.full(len(row), -1, dtype=np.int32)
    if p.response_table is None or p.mode == "off":
        nominal = quantize(target, p.bits)
        if p.bits and p.mode != "off":
            idx = np.rint(nominal * (2**p.bits) / (2 * np.pi)).astype(np.int32)
        unit = np.broadcast_to(np.exp(1j * nominal), (len(frequencies), len(nominal)))
    else:
        states = _interpolate(p.response_table, frequencies)
        centre_phase = np.angle(states[-1])
        if p.mode == "states":
            idx = np.ravel(p.state_index).astype(np.int32)
            target = centre_phase[idx]
        else:
            # Circular distance to the realised state phase. Ties use the lowest state ID.
            # Process a bounded number of elements at once for 8-bit 128x128 panels.
            for start in range(0, len(row), 512):
                block = slice(start, start + 512)
                diff = target[block, None] - centre_phase[None, :]
                idx[block] = np.argmax(np.cos(diff), axis=1)
        nominal = centre_phase[idx]
        unit = states[:, idx]

    amp = 0.0 if p.mode == "off" else p.amplitude
    scale = np.ravel(p.amplitude_scale) if p.amplitude_scale is not None else 1.0
    error = np.ravel(p.phase_error_rad) if p.phase_error_rad is not None else 0.0
    actual = unit * (amp * scale * np.exp(1j * error))
    shape = (p.rows, p.columns)
    voltage = {}
    if p.response_table and p.response_table.voltage_v is not None and p.mode != "off":
        voltage["command_voltage_v"] = np.asarray(p.response_table.voltage_v)[idx].reshape(shape)
    return {
        **voltage,
        "command_rad": np.mod(target, 2 * np.pi).reshape(shape),
        "state_index": idx.reshape(shape),
        "phase_rad": np.mod(nominal + error, 2 * np.pi).reshape(shape),
        "element_response": actual[:-1],
        "carrier_response": actual[-1],
    }
