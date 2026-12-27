"""One shared panel command maximizing mean link power over ports and frequency."""

from __future__ import annotations

import numpy as np

from .channels import db, offsets
from .config import SimulationConfig, validate
from .ris import RISBackend, _reference
from .ris_aperture import refine_ris
from .ris_optimize import program, state_values
from .ris_response import _interpolate


def check_work(c, factor=1, frames=1):
    p = c.ris
    f = c.radio.subcarriers
    m = c.antenna.rows * c.antenna.columns * c.rx_array.rows * c.rx_array.columns
    n = p.rows * p.columns
    if (
        m * f * n * factor**2 > 4_000_000
        or n * f * 2**p.bits > 20_000_000
        or frames * n * f * (m + 2**p.bits) > 160_000_000
        or frames * n > 262144
    ):
        raise ValueError("band controller exceeds the work budget")


def band_power(config, data):
    """Per-station mean power, summed over split transmit power, averaged over RX ports."""
    r, _, t, _ = _reference(config)
    power = config.transmitters[t].power_dbm
    if power is None:
        power = config.radio.power_dbm
    return float(db((abs(data["mimo_cfr"][r, :, t]) ** 2).mean()) + power)


def _coordinate(field, terms, initial, alphabet, *, sweeps):
    """Field dimensions [port_pair, frequency], terms [actuator, port_pair, frequency]."""
    state = initial.copy()

    def value(i):
        return np.exp(1j * state[i]) if alphabet is None else alphabet[:, state[i]]

    total = field.copy()
    for i, term in enumerate(terms):
        total += term * value(i)
    baseline = np.sum(abs(total) ** 2)
    if alphabet is not None:
        energy = abs(alphabet) ** 2
    for _ in range(sweeps):
        changed = False
        for i, term in enumerate(terms):
            old = value(i)
            residual = total - term * old
            corr = (term.conj() * residual).sum(0)
            if alphabet is None:
                z = corr.sum()
                if z == 0:
                    continue
                phase = np.angle(z)
                if abs(np.exp(1j * phase) - old) <= 1e-14:
                    continue
                state[i] = phase
            else:
                weights = (abs(term) ** 2).sum(0)
                scores = 2 * (alphabet.conj() * corr[:, None]).real.sum(0) + (
                    energy * weights[:, None]
                ).sum(0)
                best = int(np.argmax(scores))
                # Keep ties at the current state, including dark or disabled elements.
                if scores[best] <= scores[state[i]] + 16 * np.finfo(float).eps * abs(scores).max():
                    continue
                state[i] = best
            total = residual + term * value(i)
            changed = True
        if not changed:
            break
    return initial.copy() if np.sum(abs(total) ** 2) < baseline else state


def band_program(
    c: SimulationConfig,
    *,
    carrier_background: complex = 0j,
    band_background: np.ndarray | None = None,
    integration_factor: int = 1,
    sweeps: int = 2,
) -> SimulationConfig:
    """Improve on the carrier optimum with cyclic per-actuator updates.

    Choose one state across every port pair and frequency of the target BS and
    UE. Additional fields, when supplied, exclude the direct and RIS components.
    The criterion is mean received power for this link, not a multi-user rate.
    """
    validate(c)
    if c.ris is None or type(sweeps) is not int or not 1 <= sweeps <= 8:
        raise ValueError("expected a RIS and one to eight sweeps")
    if type(integration_factor) is not int or not 1 <= integration_factor <= 16:
        raise ValueError("expected integer integration_factor from 1 to 16")
    check_work(c, integration_factor)
    seed = program(c, background=carrier_background, integration_factor=integration_factor)
    p = seed.ris
    k = integration_factor
    grid = refine_ris(seed, k) if k > 1 else seed
    data = RISBackend().solve(grid)
    r, _, t, _ = _reference(c)
    base = data["mimo_direct"][r, :, t].copy()
    if band_background is not None:
        other = np.asarray(band_background, complex)
        if base.shape != other.shape or not np.isfinite(other).all():
            raise ValueError("background requires [RX port, TX port, frequency] and finite values")
        base += other
    elif carrier_background != 0j:
        raise ValueError("supply a matching broadband background with the carrier background")
    n = p.rows * p.columns
    nfreq = c.radio.subcarriers
    x = data["all_h_ru"][r, :, None] * data["all_h_br"][t, None]
    # Every midpoint in one physical cell uses the same actuator.
    x = x.reshape(-1, nfreq, p.rows, k, p.columns, k).sum(axis=(3, 5)).reshape(-1, nfreq, n)
    coeff = np.full(n, p.amplitude, complex)
    if p.phase_error_rad is not None:
        coeff *= np.exp(1j * np.ravel(p.phase_error_rad))
    if p.amplitude_scale is not None:
        coeff *= np.ravel(p.amplitude_scale)
    x *= coeff
    states = None
    if p.bits:
        initial = data["state_index"][::k, ::k].ravel()
        states = (
            _interpolate(p.response_table, c.radio.frequency_hz + offsets(c.radio))
            if p.response_table
            else np.broadcast_to(state_values(c), (nfreq, 2**p.bits))
        )
    else:
        initial = np.ravel(p.phase_rad)
    selected = _coordinate(
        base.reshape(-1, nfreq), np.moveaxis(x, -1, 0), initial, states, sweeps=sweeps
    )
    matrix = selected.reshape(p.rows, p.columns)
    if p.response_table:
        p.state_index = matrix.tolist()
    elif p.bits:
        p.phase_rad = (matrix * (2 * np.pi / 2**p.bits)).tolist()
    else:
        p.phase_rad = (matrix % (2 * np.pi)).tolist()
    validate(seed)
    return seed
