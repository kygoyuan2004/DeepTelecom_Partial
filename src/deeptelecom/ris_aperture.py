"""Hold a hardware program fixed while sampling the physical aperture more finely."""

from __future__ import annotations

import numpy as np

from .config import SimulationConfig, validate
from .ris import RISBackend


def freeze_ris(config: SimulationConfig) -> SimulationConfig:
    """Resolve one common carrier program. Keep cell errors, state tables and geometry."""
    data = RISBackend().solve(config)
    q = config.model_copy(deep=True)
    p = q.ris
    if p.mode == "off":
        return q
    p.codebook = p.code_index = p.gradient_rad = p.focus_position_m = p.direction = None
    if p.response_table is None:
        p.mode = "fixed"
        # Quantization ties can change after wrapping the requested angle modulo 2π.
        nominal = data["state_index"] * (2 * np.pi / 2**p.bits) if p.bits else data["command_rad"]
        p.phase_rad = nominal.tolist()
    else:
        p.mode = "states"
        p.phase_rad = None
        p.state_index = data["state_index"].tolist()
    validate(q)
    return q


def refine_ris(config: SimulationConfig, factor: int = 2) -> SimulationConfig:
    """Use factor² midpoint samples per command. Do not optimize the returned subcells.

    The phase state, complex offsets, and fill fraction are held constant within each
    original cell. This is a simulation mesh. It adds no independent actuators.
    """
    if type(factor) is not int or not 1 <= factor <= 16:
        raise ValueError("expected integer refinement factor 1..16")
    p = config.ris
    if p is None or max(p.rows, p.columns) * factor > 128:
        raise ValueError("refinement requires a RIS with at most 128 samples per dimension")
    q = freeze_ris(config)
    s = q.ris
    for key in ("phase_rad", "state_index", "amplitude_scale", "phase_error_rad"):
        grid = getattr(s, key)
        if grid is not None:
            setattr(s, key, np.repeat(np.repeat(grid, factor, axis=0), factor, axis=1).tolist())
    s.rows *= factor
    s.columns *= factor
    s.spacing_m /= factor
    if s.row_spacing_m is not None:
        s.row_spacing_m /= factor
    validate(q)
    return q
