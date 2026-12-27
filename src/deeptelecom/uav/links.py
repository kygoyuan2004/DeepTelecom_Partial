"""Per-leg carrier responses and monostatic port-pair echoes for one moving point cloud."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import c

from deeptelecom.antennas import field, ports
from deeptelecom.weather import loss_db

if TYPE_CHECKING:
    from deeptelecom.config import SimulationConfig

Arrays = dict[str, np.ndarray]


def station_clearance(config: SimulationConfig) -> float:
    """One wavelength from every port and Fraunhofer distance for synthetic arrays."""
    wl = c / config.radio.frequency_hz
    margin = wl
    for panel in (config.antenna, config.rx_array):
        diameter = wl * np.hypot(
            (panel.rows - 1) * panel.vertical_spacing_lambda,
            (panel.columns - 1) * panel.horizontal_spacing_lambda,
        )
        margin = max(margin, wl + diameter / 2)
        if panel.synthetic_array:
            margin = max(margin, 2 * diameter**2 / wl)
    return float(margin)


def _carrier(config: SimulationConfig, delta: np.ndarray):
    distance = np.linalg.norm(delta, axis=-1)
    elevation = np.rad2deg(np.arctan2(delta[..., 2], np.hypot(delta[..., 0], delta[..., 1])))
    wavelength = c / config.radio.frequency_hz
    loss = loss_db(config.weather, config.radio.frequency_hz, distance, elevation)
    raw = wavelength / (4 * np.pi * distance) * np.exp(-2j * np.pi * distance / wavelength)
    return distance, loss, raw


def _leg(config, array, node, xyz, points, delta, distance, loss, raw):
    """Return raw and corrected fields with axes (time,scatterer,port)."""
    if array.synthetic_array:
        # First-order path expansion about the phase centre. Positive offset approaches target.
        projection = (delta @ (xyz - node.position_m).T) / distance[..., None]
        centre = field(array, node, delta) * raw
        h0 = centre[..., None] * np.exp(2j * np.pi * projection * (config.radio.frequency_hz / c))
        weather = loss[..., None]
    else:
        directions = points[..., None, :] - xyz
        _, weather, h0 = _carrier(config, directions)
        h0 *= field(array, node, directions)
    return h0, h0 * 10 ** (-weather / 20)


def _pair(rx: np.ndarray, tx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Coherent TX scatter RX sum. Reciprocity gives a transpose without conjugation."""
    if rx is tx and tx.shape[-1] == 1:
        return (weights * tx[..., 0] ** 2).sum(axis=-1)[None, None, :]
    matrix = rx.swapaxes(-1, -2) @ (tx * weights[None, :, None])
    return np.moveaxis(matrix, 0, -1)


def combine(matrix: np.ndarray) -> np.ndarray:
    """Equal-phase unit-norm beamforming. Preserve the one-port case bit for bit."""
    nr, nt = matrix.shape[-3:-1]
    if nr == nt == 1:
        return matrix[..., 0, 0, :]
    return matrix.sum(axis=(-3, -2)) / np.sqrt(nr * nt)


def site_layout(config: SimulationConfig) -> Arrays:
    tx, rx = config.antenna, config.rx_array
    freq = config.radio.frequency_hz
    sites = config.transmitters
    return {
        "tx_ports_m": np.stack([ports(tx, n, freq) for n in sites]),
        "rx_ports_m": np.stack([ports(rx, n, freq) for n in sites]),
        "site_power_dbm": np.array(
            [n.power_dbm if n.power_dbm is not None else config.radio.power_dbm for n in sites]
        ),
    }


def links(config: SimulationConfig, data: Arrays, layout: Arrays) -> Arrays:
    """Limit temporary per-port fields to blocks of slow-time samples."""
    tx, rx = config.antenna, config.rx_array
    xyz = data["scatterer_m"]
    weights = data["scatterer_weight"]
    samples, count, _ = xyz.shape
    b = len(config.transmitters)
    r, t = rx.rows * rx.columns, tx.rows * tx.columns
    chunk = max(1, 131072 // (count * (t + r) + r * t))
    matrix = np.empty((b, r, t, samples), complex)
    matrix0 = np.empty_like(matrix)
    incident = np.empty((b, samples))
    h0 = np.empty((b, samples, count), complex)
    ranges = np.empty(h0.shape)
    loss = np.empty_like(ranges)
    doppler = np.empty_like(ranges)
    for j, node in enumerate(config.transmitters):
        pos_tx, pos_rx = layout["tx_ports_m"][j], layout["rx_ports_m"][j]
        power = 10 ** (float(layout["site_power_dbm"][j]) / 10)
        for i in range(0, samples, chunk):
            sl = slice(i, i + chunk)
            delta = xyz[sl] - node.position_m
            distance, weather, raw = _carrier(config, delta)
            ranges[j, sl], loss[j, sl] = distance, weather
            h0[j, sl] = raw * field(tx, node, delta)
            radial = np.sum(delta * data["scatterer_velocity_m_s"][sl], axis=-1) / distance
            doppler[j, sl] = -2 * radial / (c / config.radio.frequency_hz)
            tx0, tx_h = _leg(config, tx, node, pos_tx, xyz[sl], delta, distance, weather, raw)
            if tx == rx:
                rx0, rx_h = tx0, tx_h
            else:
                rx0, rx_h = _leg(config, rx, node, pos_rx, xyz[sl], delta, distance, weather, raw)
            matrix0[j, :, :, sl] = _pair(rx0, tx0, weights)
            matrix[j, :, :, sl] = _pair(rx_h, tx_h, weights)
            beam = tx_h[:, 0, 0] if t == 1 else tx_h[:, 0, :].sum(axis=-1) / np.sqrt(t)
            incident[j, sl] = power * abs(beam) ** 2
    return {
        "range_m": ranges,
        "one_way_raw": h0,
        "one_way": h0 * 10 ** (-loss / 20),
        "weather_loss_db": loss,
        "doppler_hz": doppler,
        "round_trip_delay_s": 2 * ranges / c,
        "incident_body_power_mw": incident,
        "echo_ports_raw": matrix0,
        "echo_ports": matrix,
    }
