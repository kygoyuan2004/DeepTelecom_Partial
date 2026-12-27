"""Carrier-optimal controls for a single receiver port and one passive phase program."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from .channels import offsets
from .config import SimulationConfig, validate
from .ris import RISBackend
from .ris_response import _interpolate


def state_values(c: SimulationConfig) -> np.ndarray:
    """State phasors before the common passive amplitude and individual cell errors."""
    p = c.ris
    if p.response_table:
        return _interpolate(p.response_table, np.array([c.radio.frequency_hz]))[0]
    if not p.bits:
        raise ValueError("continuous panel has no discrete state table")
    return np.exp(2j * np.pi * np.arange(2**p.bits) / (2**p.bits))


def optimal_states(direct: complex, links: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Exact scalar objective, maximize |d + sum(h_n q_n)| over a finite alphabet.

    A farthest point of the complex Minkowski sum is a vertex. Traverse the
    support direction once, updating the sum when a cell exposes its next edge.
    Only hull vertices matter. The direct field is included in each norm.
    """
    z = np.asarray(links, complex).ravel()
    a = np.asarray(states, complex).ravel()
    if (
        not len(z)
        or not len(a)
        or not np.isfinite(direct)
        or not np.isfinite(z).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("finite direct, element links and nonempty states required")
    if np.max(abs(a)) > 1 + 1e-12:
        raise ValueError("non-passive phase state")
    indices = np.zeros(len(z), np.int32)
    active = np.flatnonzero(z)
    if not len(active):
        return indices
    values, original = np.unique(a, return_index=True)
    if len(values) == 1:
        return indices
    points = np.column_stack([values.real, values.imag])
    if np.linalg.matrix_rank(points - points[0], tol=1e-13) < 2:
        along = points[:, np.argmax(np.ptp(points, axis=0))]
        hull = np.array([along.argmin(), along.argmax()])
    else:
        hull = ConvexHull(points).vertices
    q = values[hull]
    edges = np.roll(q, -1) - q
    n, k = len(active), len(q)
    if n * k > 4_194_304:
        raise ValueError("phase optimization budget exceeded")
    # Outward normals of a counterclockwise polygon. An edge points to the next state.
    angle = (np.angle(z[active])[:, None] + np.angle(-1j * edges)[None, :]) % (2 * np.pi)
    start = angle.argmin(axis=1)
    order = np.argsort(angle, axis=None, kind="stable")
    del angle
    value = direct + np.sum(z[active] * q[start])
    best = float(abs(value))
    count = 0
    # Limit temporary allocations on 128 x 128 panels with 8-bit states.
    for i in range(0, len(order), 65536):
        ix = order[i : i + 65536]
        running = value + np.cumsum(z[active[ix // k]] * edges[ix % k])
        j = int(np.argmax(abs(running)))
        if abs(running[j]) > best:
            best = float(abs(running[j]))
            count = i + j + 1
        value = running[-1]
    flips = np.bincount(order[:count] // k, minlength=n)
    indices[active] = original[hull[(start + flips) % k]]
    return indices


def carrier(c: SimulationConfig):
    """Evaluate at the physical carrier, including when an OFDM grid omits DC."""
    validate(c)
    if c.ris is None:
        raise ValueError("a RIS backend is required")
    q = c.model_copy(deep=True)
    if not np.any(offsets(q.radio) == 0) or q.radio.subcarriers != 1:
        q.radio.offsets_hz = None
        q.radio.subcarriers = 1
    return RISBackend().solve(q)


def program(
    c: SimulationConfig,
    *,
    phase_offset=None,
    amplitude_scale=None,
    background: complex = 0j,
    integration_factor: int = 1,
) -> SimulationConfig:
    """Return a new config carrying the chosen commands. No observation labels enter here."""
    if (
        not np.isscalar(background)
        or not isinstance(background, (int, float, complex))
        or not np.isfinite(background)
    ):
        raise ValueError("background must be a finite scalar field")
    if type(integration_factor) is not int or not 1 <= integration_factor <= 16:
        raise ValueError("integration_factor must be an integer between 1 and 16")
    p = c.ris
    grid = c
    if integration_factor != 1:
        from .ris_aperture import refine_ris

        grid = refine_ris(c, integration_factor)
    data = carrier(grid)
    if p.focus_position_m is not None or p.direction is not None:
        raise ValueError(
            "optimize for an enumerated receiver, not a virtual focal point or direction"
        )
    z = data["h_br"][0] * data["h_ru"][0] * p.amplitude
    # The actuator is common to its physical subcells. Sum voltages before choosing a state.
    if integration_factor != 1:
        z = z.reshape(p.rows, integration_factor, p.columns, integration_factor).sum((1, 3)).ravel()
    direct = data["direct"][0] + background
    if phase_offset is None:
        phase_offset = p.phase_error_rad
    if amplitude_scale is None:
        amplitude_scale = p.amplitude_scale
    if phase_offset is not None:
        phi = np.asarray(phase_offset, float)
        if phi.shape != (p.rows, p.columns) or not np.isfinite(phi).all():
            raise ValueError("phase_offset shape or values invalid")
        z = z * np.exp(1j * phi.ravel())
    if amplitude_scale is not None:
        amp = np.asarray(amplitude_scale, float)
        if (
            amp.shape != (p.rows, p.columns)
            or not np.isfinite(amp).all()
            or np.any((amp < 0) | (amp > 1))
        ):
            raise ValueError("amplitude_scale shape or values invalid")
        z = z * amp.ravel()
    cfg = c.model_copy(deep=True)
    a = cfg.ris
    a.codebook = a.code_index = a.gradient_rad = a.phase_rad = a.state_index = None
    shape = (a.rows, a.columns)
    if a.bits:
        values = state_values(c)
        indices = optimal_states(direct, z, values)
        if a.response_table:
            a.mode = "states"
            a.state_index = indices.reshape(shape).tolist()
        else:
            a.mode = "fixed"
            a.phase_rad = (np.angle(values[indices]) % (2 * np.pi)).reshape(shape).tolist()
    else:
        a.mode = "fixed"
        a.phase_rad = ((np.angle(direct) - np.angle(z)) % (2 * np.pi)).reshape(shape).tolist()
    validate(cfg)
    return cfg
