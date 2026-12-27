"""Synchronized, time-gated narrowband response of a moving one-bit panel.

Each pose is the panel centre in metres and extrinsic roll, pitch, yaw (rad).
A binary state vector is a command, including the passive all-zero pattern.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .antennas import field, ports
from .channels import C
from .config import SimulationConfig, validate
from .ris import _basis, _reference, cells
from .weather import loss_db


def check_flight_config(c):
    validate(c)
    p = c.ris
    if p is None or c.solver.backend != "ris" or p.bits != 1 or c.propagation.los:
        raise ValueError("time-gated flight requires RIS, 1-bit states and los=false")
    if c.radio.subcarriers != 1 or c.radio.offsets_hz not in (None, [0.0]):
        raise ValueError("flight requires one carrier without offset")
    if c.scene.id != "outdoor" or c.scene.surfaces:
        raise ValueError("the flight kernel requires unobstructed free-space legs")
    if p.mode != "focus" or p.focus_position_m is not None:
        raise ValueError(
            "flight uses states from the track. Supply a nominal focus configuration without extra controls"
        )


@dataclass
class PanelTrack:
    time_s: np.ndarray
    position_m: np.ndarray
    rpy_rad: np.ndarray
    states: np.ndarray

    def check(self, c: SimulationConfig):
        check_flight_config(c)
        p = c.ris
        if (
            not all(
                isinstance(x, np.ndarray) and x.dtype.kind in "uif"
                for x in (self.time_s, self.position_m, self.rpy_rad)
            )
            or self.time_s.ndim != 1
        ):
            raise ValueError("timestamps and poses must be real arrays")
        if not isinstance(self.states, np.ndarray) or self.states.dtype.kind not in "buif":
            raise ValueError("expected binary state arrays")
        n = len(self.time_s)
        if not 1 <= n <= 100000 or n * p.rows * p.columns > 8_000_000:
            raise ValueError("flight budget exceeded")
        if (
            self.time_s.shape != (n,)
            or self.position_m.shape != (n, 3)
            or self.rpy_rad.shape != (n, 3)
        ):
            raise ValueError("expected one xyz and one roll-pitch-yaw triplet per timestamp")
        if not all(np.isfinite(x).all() for x in (self.position_m, self.rpy_rad, self.time_s)):
            raise ValueError("invalid pose or timestamp")
        if (np.abs(self.position_m.astype(float)) > 100000).any():
            raise ValueError("tracked position outside scene coordinate domain")
        if (self.time_s[1:] < self.time_s[:-1]).any():
            raise ValueError("timestamps must be in acquisition order")
        if self.states.shape != (n, p.rows, p.columns) or not np.isin(self.states, [0, 1]).all():
            raise ValueError("expected a binary grid for each time sample")

    def snapshot(self, c: SimulationConfig, index: int) -> SimulationConfig:
        """Resolve one command into a fully reproducible static configuration."""
        self.check(c)
        if (
            isinstance(index, bool)
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(self.time_s)
        ):
            raise ValueError("flight snapshot index out of range")
        cfg = c.model_copy(deep=True)
        p = cfg.ris
        u, _ = _basis(p)
        rotation = Rotation.from_euler("xyz", self.rpy_rad[index])
        p.normal = rotation.apply(p.normal).tolist()
        p.column_axis = rotation.apply(u).tolist()
        p.roll_rad = 0.0
        p.position_m = self.position_m[index].tolist()
        p.codebook = p.code_index = p.gradient_rad = p.focus_position_m = p.direction = None
        state = self.states[index].astype(int)
        if p.response_table is None:
            p.mode, p.phase_rad, p.state_index = "fixed", (np.pi * state).tolist(), None
        else:
            p.mode, p.phase_rad, p.state_index = "states", None, state.tolist()
        validate(cfg)
        return cfg


def flight_components(c: SimulationConfig, track: PanelTrack) -> np.ndarray:
    """Two complex sums [frame,state] before the common state lookup and efficiency."""
    track.check(c)
    p = c.ris
    fc = c.radio.frequency_hz
    r, v, t, u = _reference(c)
    tx, rx = c.transmitters[t], c.receivers[r]
    ingress = ports(c.antenna, tx, fc)[u]
    egress = ports(c.rx_array, rx, fc)[v]
    body = cells(p)[0] - p.position_m
    col, row = _basis(p)
    half_col = col * (p.columns * p.spacing_m / 2)
    half_row = row * (p.rows * p.row_pitch_m / 2)
    area = p.spacing_m * p.row_pitch_m * p.fill_factor
    coeff = np.ones(len(body), complex)
    if p.phase_error_rad is not None:
        coeff *= np.exp(1j * np.ravel(p.phase_error_rad))
    if p.amplitude_scale is not None:
        coeff *= np.ravel(p.amplitude_scale)
    result = np.empty((len(track.time_s), 2), complex)
    step = max(1, 100000 // len(body))
    for start in range(0, len(track.time_s), step):
        sl = slice(start, start + step)
        R = Rotation.from_euler("xyz", track.rpy_rad[sl])
        normal = R.apply(p.normal)
        xyz = track.position_m[sl, None, :] + np.einsum("ijk,nk->inj", R.as_matrix(), body)
        low = track.position_m[sl, 2] - abs(R.apply(half_col)[:, 2]) - abs(R.apply(half_row)[:, 2])
        if np.any(low < 0) or np.any(xyz[..., 2] <= 0):
            raise ValueError("tracked cell below ground")
        # Exactly the same voltage reference as the two single-hop aperture legs.
        h = np.broadcast_to(coeff, xyz.shape[:2]).copy()
        for endpoint, array, node in ((ingress, c.antenna, tx), (egress, c.rx_array, rx)):
            diff = endpoint - xyz
            d = np.linalg.norm(diff, axis=-1)
            projection = np.einsum("ijk,ik->ij", diff, normal)
            if np.min(projection) < max(C / fc, 2 * max(p.spacing_m, p.row_pitch_m)):
                raise ValueError("tracked port behind panel or in cell reactive zone")
            h *= field(array, node, -diff) * np.sqrt(area * projection / (4 * np.pi * d)) / d
            h *= np.exp(-2j * np.pi * fc * d / C)
            if c.weather.enabled:
                el = np.rad2deg(np.arcsin(np.clip(diff[..., 2] / d, -1, 1)))
                h *= 10 ** (-loss_db(c.weather, fc, d, el) / 20)
        idx = track.states[sl].reshape(h.shape).astype(bool)
        for state in (0, 1):
            result[sl, state] = np.sum(h, axis=1, where=idx == state)
    return result


def flight_channel(c: SimulationConfig, track: PanelTrack) -> np.ndarray:
    """Return the normalized complex channel for the chosen TX/RX port pair."""
    from .ris_response import _interpolate

    legs = flight_components(c, track)
    p = c.ris
    states = (
        np.array([1.0, -1.0])
        if p.response_table is None
        else _interpolate(p.response_table, np.array([c.radio.frequency_hz]))[0]
    )
    return p.amplitude * (legs @ states)
