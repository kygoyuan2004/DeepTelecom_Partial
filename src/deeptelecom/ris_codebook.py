"""Evaluate a finite book of common commands, reusing the same two propagation legs."""

from __future__ import annotations

import numpy as np

from .channels import C, db
from .config import SimulationConfig, validate
from .ris import RISBackend, _reference
from .ris_response import controls


def scan_codebook(c: SimulationConfig, objective="worst"):
    """Choose one panel state for the band. Each receiver uses its associated transmitter.

    A focus configuration requests one candidate per receiver. A codebook configuration
    scores every supplied candidate. Scores use mean power in mW, never mean dBm.
    """
    validate(c)
    if objective not in ("worst", "sum", "reference"):
        raise ValueError("choose worst, sum or reference")
    p = c.ris
    if p is None or p.mode not in {"focus", "codebook"} or p.focus_position_m is not None:
        raise ValueError("expected a RIS codebook or focus mode without virtual target")
    r, v, t, u = _reference(c)
    names = [tx.name for tx in c.transmitters]
    tx_index = [names.index(rx.associated_tx) if rx.associated_tx else t for rx in c.receivers]
    automatic = p.mode == "focus"
    count = len(c.receivers) if automatic else len(p.codebook)
    if (
        count > 64
        or count * len(c.receivers) * p.rows * p.columns * c.radio.subcarriers > 80_000_000
    ):
        raise ValueError("codebook evaluation budget exceeded")
    data = RISBackend().solve(c)
    freq = np.r_[c.radio.frequency_hz + data["offsets_hz"], c.radio.frequency_hz]
    i, j = np.indices((p.rows, p.columns)).reshape(2, -1)
    coefficients = data["all_h_ru"][:, v] * data["all_h_br"][tx_index, u]
    direct = data["mimo_direct"][np.arange(len(tx_index)), v, tx_index, u]
    mw = 10 ** (
        np.asarray(
            [
                c.radio.power_dbm
                if c.transmitters[k].power_dbm is None
                else c.transmitters[k].power_dbm
                for k in tx_index
            ]
        )
        / 10
    )
    values = []
    candidate = p.model_copy(deep=True)
    best_phase = None
    best = -1.0
    winner = 0
    for index in range(count):
        if automatic:
            tx = tx_index[index]
            distance = data["all_distance_br_m"][tx, u] + data["all_distance_ru_m"][index, v]
            reference = data["direct_tau_s"][index, v, tx, u] * C if c.propagation.los else 0.0
            phi = (2 * np.pi * c.radio.frequency_hz * (distance - reference) / C) % (2 * np.pi)
            candidate.mode = "fixed"
            candidate.phase_rad = phi.reshape(p.rows, p.columns).tolist()
        else:
            candidate.code_index = index
        response = controls(candidate, freq, None, None, i, j)["element_response"]
        h = direct + np.einsum("rfn,fn->rf", coefficients, response)
        powers = mw * np.mean(abs(h) ** 2, axis=1)
        values.append(powers)
        score = {"worst": powers.min(), "sum": powers.sum(), "reference": powers[r]}[objective]
        if score > best:
            best = float(score)
            winner = index
            best_phase = candidate.phase_rad
    q = c.model_copy(deep=True)
    if automatic:
        q.ris.mode = "fixed"
        q.ris.phase_rad = best_phase
    else:
        q.ris.code_index = winner
    validate(q)
    report = dict(
        objective=objective,
        source="one focus per receiver" if automatic else "provided codebook",
        scores="linear mean over configured frequencies per link, then objective. No interference or joint transmission.",
        selected=winner,
        selected_score_mw=best,
        tx_port=u,
        rx_port=v,
        links=[
            {"rx": rx.name, "tx": names[k]} for rx, k in zip(c.receivers, tx_index, strict=True)
        ],
        candidate_by_link_dbm=[
            [float(x) if np.isfinite(x) else None for x in db(vals)] for vals in values
        ],
    )
    return q, report
