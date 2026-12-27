"""Signal-chain checks for the scalar point-echo backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import c

from deeptelecom.antennas import field
from deeptelecom.weather import specific_attenuation

from .links import combine
from .point import _ATTITUDE, _fleet_entry, _layout, _phase, _target, _validate, spectrum

if TYPE_CHECKING:
    from deeptelecom.config import SimulationConfig

_PORTS = {"echo_ports", "echo_ports_raw"}
_ADDITIONS = (
    _ATTITUDE
    | _PORTS
    | {"site_power_dbm", "tx_ports_m", "rx_ports_m", "echo_sqrt_mw", "echo_power_mw"}
)


def _legacy(config, data):
    """Support the original 24 fields only where the old scalar equation still applies."""
    if _ADDITIONS.intersection(data):
        return False
    u, a = config.uav, config.antenna
    return (
        not config.companions
        and a.rows == a.columns == 1
        and a.pattern == "iso"
        and config.rx_antenna is None
        and all(node.power_dbm is None for node in config.transmitters)
        and not any((u.roll_deg, u.yaw_deg, u.roll_rate_deg_s, u.yaw_rate_deg_s))
        and not any(u.rotor_rpm_offsets)
        and u.rotor_directions == [1] * 4
        and u.rotor_phase_offsets_deg == [0, 90, 180, 270]
        and u.body_weight == 1
        and u.blade_weight == 0.18
        and u.trajectory.interpolation == "linear"
    )


def _match(data, key, expected, index=None, count=None):
    value = data.get(key)
    shape = expected.shape if index is None else (count, *expected.shape)
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise ValueError(f"Invalid {key} shape. Expected {shape}")
    if index is not None:
        value = value[index]
    if value.dtype.kind != expected.dtype.kind or not np.allclose(
        value, expected, rtol=2e-8, atol=0
    ):
        raise ValueError(f"{key} inconsistent with UAV propagation")


def _centre_field(config, data):
    """Cross-check carrier cycles and slant loss independently at the TX centre."""
    _, samples, count = data["range_m"].shape
    chunk = max(1, 65536 // count)
    for b, node in enumerate(config.transmitters):
        for start in range(0, samples, chunk):
            sl = slice(start, start + chunk)
            _verify_block(config, data, node, b, sl)


def _verify_block(config, data, node, b, sl):
    freq = config.radio.frequency_hz
    distance = data["range_m"][b, sl]
    direction = data["scatterer_m"][sl] - node.position_m
    cycles = (distance / c) * freq
    raw = (
        field(config.antenna, node, direction) * np.exp(-2j * np.pi * cycles) / (4 * np.pi * cycles)
    )
    elevation = np.rad2deg(np.arcsin(np.clip(direction[..., 2] / distance, -1, 1)))
    gamma = specific_attenuation(freq, config.weather, elevation_deg=elevation, cache=False)
    lost = gamma.total * distance * config.weather.exposure_fraction / 1000
    if not np.allclose(raw, data["one_way_raw"][b, sl], rtol=2e-6, atol=0):
        raise ValueError("one_way_raw inconsistent with carrier cycles")
    if not np.allclose(lost, data["weather_loss_db"][b, sl], rtol=2e-6, atol=1e-13):
        raise ValueError("weather_loss_db inconsistent with slant path")


def verify(config: SimulationConfig, data: dict[str, np.ndarray]) -> None:
    """Rebuild each trajectory and its returns, then verify the aggregate and its STFT."""
    _validate(config)
    layout = _layout(config)
    legacy = _legacy(config, data)
    for key, expected in layout.items():
        if not legacy or key not in _ADDITIONS:
            _match(data, key, expected)
    phase = _phase(config)
    targets = [config.uav, *config.companions]
    total = {}
    if not config.companions and any(k.startswith("fleet_") for k in data):
        raise ValueError("Unexpected fleet fields for a single target")
    for i, uav in enumerate(targets):
        target = _target(config, uav, phase, layout)
        if i == 0:
            for key, expected in target.items():
                if key not in _PORTS and (not legacy or key not in _ATTITUDE):
                    _match(data, key, expected)
            _centre_field(config, data)
        if config.companions:
            for key, expected in _fleet_entry(target).items():
                _match(data, key, expected, i, len(targets))
        for key in _PORTS:
            if i == 0:
                total[key] = target[key]
            else:
                total[key] += target[key]
        del target
    for key, matrix in total.items():
        if not legacy:
            _match(data, key, matrix)
        _match(data, key.replace("_ports", ""), combine(matrix))
    if not legacy:
        scaled = combine(total["echo_ports"]) * 10 ** (layout["site_power_dbm"][:, None] / 20)
        _match(data, "echo_sqrt_mw", scaled)
        _match(data, "echo_power_mw", abs(scaled) ** 2)
    for key, expected in spectrum(data["echo"], config.uav, config.radio.sample_rate_hz).items():
        _match(data, key, expected)
