"""Static co-polarized scalar aperture. One physical phase program per panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .channels import C, db, offsets
from .ris_response import controls, quantize, validate_controls
from .ris_visibility import check_scene, visible
from .weather import loss_db

if TYPE_CHECKING:
    from .config import SimulationConfig


def combine(direct, h_br, h_ru, phase, amplitude):
    return direct + (h_br * h_ru * amplitude * np.exp(1j * phase)).sum(-1)


def _basis(p):
    n = np.asarray(p.normal, dtype=float)
    if abs(np.linalg.norm(n) - 1) > 1e-6:
        raise ValueError("normal must be unit length")
    if p.column_axis is None:
        u = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.999 else [1, 0, 0])
    else:
        u = np.array(p.column_axis, dtype=float)
        if abs(u @ n) > 1e-6 or abs(np.linalg.norm(u) - 1) > 1e-6:
            raise ValueError("column_axis must be a unit vector perpendicular to normal")
        u -= n * (u @ n) / (n @ n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    u = np.cos(p.roll_rad) * u + np.sin(p.roll_rad) * v
    v = np.cross(n, u)
    return u, v


def cells(p):
    u, v = _basis(p)
    i, j = np.indices((p.rows, p.columns)).reshape(2, -1)
    row = (i[:, None] - (p.rows - 1) / 2) * v
    column = (j[:, None] - (p.columns - 1) / 2) * u
    if p.spacing_m == p.row_pitch_m:
        xyz = p.position_m + p.spacing_m * (row + column)
    else:
        xyz = p.position_m + (p.row_pitch_m * row + p.spacing_m * column)
    return xyz, i, j


def leg(c, delta):
    d = np.linalg.norm(delta, axis=-1)
    angle = np.rad2deg(np.arcsin(delta[..., 2] / d))
    loss = (
        loss_db(c.weather, c.radio.frequency_hz, d, angle)
        if c.weather.enabled
        else np.zeros_like(d)
    )
    return d, loss


def _reference(c: SimulationConfig) -> tuple[int, int, int, int]:
    p = c.ris

    def device(name, nodes, label):
        if not nodes:
            raise ValueError("RIS requires at least one transmitter and receiver")
        if name is None:
            return 0
        for i, n in enumerate(nodes):
            if n.name == name:
                return i
        raise ValueError(f"unknown RIS {label} {name!r}")

    return (
        device(p.target_rx, c.receivers, "target_rx"),
        p.target_rx_port,
        device(p.target_tx, c.transmitters, "target_tx"),
        p.target_tx_port,
    )


def _layout(c):
    from .antennas import ports

    fc = c.radio.frequency_hz
    tx = np.stack([ports(c.antenna, node, fc) for node in c.transmitters])
    rx = np.stack([ports(c.rx_array, node, fc) for node in c.receivers])
    return tx, rx


def _cut(normal, centre, span):
    axis = np.cross(normal, [0, 0, 1] if abs(normal[2]) < 0.999 else [1, 0, 0])
    axis /= np.linalg.norm(axis)
    return centre + np.linspace(-span, span, 21)[:, None] * axis


def panel_cost(c: SimulationConfig) -> dict[str, int]:
    """Raw work units. No estimate of actual CPU time or allocator overhead."""
    p = c.ris
    n = p.rows * p.columns
    t = len(c.transmitters) * c.antenna.rows * c.antenna.columns
    r = len(c.receivers) * c.rx_array.rows * c.rx_array.columns
    f = c.radio.subcarriers
    return {
        "elements": n,
        "port_pairs": r * t,
        "element_frequencies": f * n,
        "leg_coefficients": (r + t) * f * n,
        "mimo_coefficients": r * t * f,
        "cascade_products": r * t * f * n,
    }


def validate_panel(c: SimulationConfig) -> None:
    p = c.ris
    if p is None:
        raise ValueError("missing RIS panel")
    r, v, t, u = _reference(c)
    if u >= c.antenna.rows * c.antenna.columns or v >= c.rx_array.rows * c.rx_array.columns:
        raise ValueError("RIS reference port outside array")
    if any(any(n.velocity_m_s) for n in c.transmitters + c.receivers):
        raise ValueError("RIS requires static terminals")
    if c.antenna.polarization != c.rx_array.polarization:
        raise ValueError("RIS requires matched scalar polarization")
    budget = panel_cost(c)
    if (
        budget["element_frequencies"] > 400_000
        or budget["leg_coefficients"] > 1_600_000
        or budget["mimo_coefficients"] > 400_000
        or budget["cascade_products"] > 60_000_000
    ):
        raise ValueError("RIS port, frequency or element budget exceeded")
    fc = c.radio.frequency_hz
    freq = np.r_[fc + offsets(c.radio), fc]
    if max(p.spacing_m, p.row_pitch_m) > C / (2 * max(freq)):
        raise ValueError("RIS pitch exceeds half wavelength at the highest frequency")
    validate_controls(p, freq)
    xyz, _, _ = cells(p)
    if xyz[:, 2].min() <= 0:
        raise ValueError("panel below ground")
    tx, rx = _layout(c)
    cut = _cut(p.normal, rx[r, v], p.cut_half_span_m)
    if p.focus_position_m is not None:
        points = np.vstack([cut, p.focus_position_m])
    else:
        points = cut
    guard = max(0.001, C / min(freq))
    side = np.vstack([tx.reshape(-1, 3), rx.reshape(-1, 3), points])
    col_vec, row_vec = _basis(p)
    du = col_vec * p.spacing_m * p.columns / 2
    dv = row_vec * p.row_pitch_m * p.rows / 2
    corners = np.array([du + dv, du - dv, -du - dv, -du + dv]) + p.position_m
    check_scene(c, corners, side)
    if np.any((side - p.position_m) @ p.normal < max(2 * p.spacing_m, guard)):
        raise ValueError(
            "terminal or focal point must be in front and outside cell reactive region"
        )
    if np.any(np.linalg.norm(points - tx[t, u], axis=-1) < guard):
        raise ValueError("coverage cut or focal point intersects transmitter near field")
    pair_delta = rx.reshape(-1, 1, 3) - tx.reshape(1, -1, 3)
    if np.any(np.linalg.norm(pair_delta, axis=-1) < guard):
        raise ValueError("TX/RX ports too close for free-space propagation")


def _legs(c, array, node, coordinates, xyz, freq):
    from .antennas import field

    delta = coordinates[..., None, :] - xyz
    length, loss = leg(c, delta)
    cosine = np.maximum(delta @ c.ris.normal / length, 0.0)
    # The same projected cell aperture enters once in the product of the two fields.
    coeff = (
        np.sqrt(c.ris.spacing_m * c.ris.row_pitch_m * c.ris.fill_factor * cosine / (4 * np.pi))
        / length
        * 10 ** (-loss / 20)
    )
    coeff *= field(array, node, -delta)
    coeff *= visible(c.scene, coordinates[..., None, :], xyz)
    h = coeff[..., None, :] * np.exp(-2j * np.pi * freq[:, None] * length[..., None, :] / C)
    return length, loss, h


def _direct(c, tx, rx, tx_pos, rx_pos, freq):
    from .antennas import field

    delta = tx_pos - rx_pos
    distance, loss = leg(c, delta)
    gain = field(c.antenna, tx, -delta) * field(c.rx_array, rx, delta)
    d = distance[..., None]
    h = (
        c.propagation.los
        * C
        / (4 * np.pi * d * freq)
        * 10 ** (-loss[..., None] / 20)
        * np.exp(-2j * np.pi * freq * d / C)
    )
    gain *= visible(c.scene, tx_pos, rx_pos)
    return distance, loss, h * gain[..., None]


def _all_legs(c, array, nodes, coordinates, xyz, freq):
    groups = (
        _legs(c, array, node, q, xyz, freq) for node, q in zip(nodes, coordinates, strict=True)
    )
    return tuple(np.stack(item) for item in zip(*groups, strict=True))


def _solve(c: SimulationConfig) -> dict[str, np.ndarray]:
    p = c.ris
    fc = c.radio.frequency_hz
    f = fc + offsets(c.radio)
    xyz, i, j = cells(p)
    tx, rx = _layout(c)
    r, v, t, u = _reference(c)
    tx0, rx0 = tx[t, u], rx[r, v]
    TX, RX = c.transmitters[t], c.receivers[r]

    # Build BS-panel and panel-UE legs independently. No [R,T,F,N] temporary.
    d1, l1, br = _all_legs(c, c.antenna, c.transmitters, tx, xyz, f)
    d2, l2, ru = _all_legs(c, c.rx_array, c.receivers, rx, xyz, f)
    focal = rx0 if p.focus_position_m is None else np.asarray(p.focus_position_m)
    path_ref = c.propagation.los * np.linalg.norm(tx0 - focal)
    focus = 2 * np.pi * fc * (d1[t, u] + np.linalg.norm(focal - xyz, axis=-1) - path_ref) / C
    rnd = np.random.default_rng(c.seed).uniform(0, 2 * np.pi, len(i))
    target = focus
    if p.mode == "steer":
        # Reference phase at the panel centre. Remove exact TX curvature and
        # retain the linear far-field approximation only for the outgoing leg.
        incoming = d1[t, u] - np.linalg.norm(tx0 - p.position_m)
        target = 2 * np.pi * fc / C * (incoming - (xyz - p.position_m) @ p.direction)
    program = controls(p, np.r_[f, fc], target, rnd, i, j)
    weight = program["element_response"]
    link_shape = (len(rx), rx.shape[1], len(tx), tx.shape[1])
    d0 = np.empty(link_shape)
    l0 = np.empty(link_shape)
    direct = np.empty((*link_shape, len(f)), complex)
    for ri, receiver in enumerate(c.receivers):
        for ti, transmitter in enumerate(c.transmitters):
            d0[ri, :, ti], l0[ri, :, ti], direct[ri, :, ti] = _direct(
                c, transmitter, receiver, tx[ti, None, :, :], rx[ri, :, None, :], f
            )
    mimo = direct + np.einsum("rvfn,tufn->rvtuf", ru, br * weight)
    ref = (r, v, t, u)
    selected = mimo[ref]
    base = direct[ref]
    # Preserve v0.1.0 operation order for ideal phases, including the original example.
    ideal = p.response_table is None and p.amplitude_scale is None and p.phase_error_rad is None
    if ideal:
        rho = p.amplitude if p.mode != "off" else 0.0
        selected[:] = combine(base, br[t, u], ru[r, v], program["phase_rad"].ravel(), rho)

    comparisons = [
        combine(base, br[t, u], ru[r, v], x, p.amplitude)
        for x in (rnd, quantize(focus, 1), quantize(focus, 2), focus)
    ]
    strategies = np.stack([base, *comparisons, selected])
    powers = np.array(
        [c.radio.power_dbm if node.power_dbm is None else node.power_dbm for node in c.transmitters]
    )
    power = powers[None, None, :, None, None] + db(abs(mimo) ** 2)

    # Use the same state at every location. The carrier is evaluated even if f omits DC.
    locations = _cut(p.normal, rx0, p.cut_half_span_m)
    carrier = np.array([fc])
    _, _, hs = _legs(c, c.rx_array, RX, locations, xyz, carrier)
    _, _, hb = _legs(c, c.antenna, TX, tx0, xyz, carrier)
    _, _, los = _direct(c, TX, RX, tx0, locations, carrier)
    los = los[:, 0]
    if ideal:
        cut = combine(los, hb[0], hs[:, 0], program["phase_rad"].ravel(), rho)
    else:
        cut = los + (hb[0] * hs[:, 0] * program["carrier_response"]).sum(-1)
    cut_fields = np.stack([los, cut])

    return {
        "element_m": xyz,
        "visible_br": visible(c.scene, tx[..., None, :], xyz),
        "visible_ru": visible(c.scene, rx[..., None, :], xyz),
        "visible_direct": visible(c.scene, tx[None, None, :, :, :], rx[:, :, None, None, :]),
        **program,
        "distance_br_m": d1[t, u],
        "distance_ru_m": d2[r, v],
        "tau_s": (d1[t, u] + d2[r, v]) / C,
        "weather_loss_db": np.stack([l1[t, u], l2[r, v]]),
        "h_br": br[t, u],
        "h_ru": ru[r, v],
        "direct": base,
        "offsets_hz": f - fc,
        "cfr": selected,
        "power_dbm": power[ref],
        "strategy_cfr": strategies,
        "strategy_dbm": powers[t] + db(abs(strategies) ** 2),
        "coverage_m": locations,
        "coverage_dbm": powers[t] + db(abs(cut_fields) ** 2),
        "coverage_cfr": cut_fields,
        "reference": np.asarray(ref, dtype=np.int32),
        "focus_m": focal.copy(),
        "tx_port_m": tx,
        "rx_port_m": rx,
        "all_h_br": br,
        "all_h_ru": ru,
        "all_distance_br_m": d1,
        "all_distance_ru_m": d2,
        "all_loss_br_db": l1,
        "all_loss_ru_db": l2,
        "direct_tau_s": d0 / C,
        "direct_loss_db": l0,
        "mimo_direct": direct,
        "mimo_cfr": mimo,
        "mimo_power_dbm": power,
    }


class RISBackend:
    def solve(self, c: SimulationConfig, local=None) -> dict[str, np.ndarray]:
        from .config import validate

        if local is not None:
            raise ValueError("RIS excludes external meshes")
        if c.solver.backend != "ris":
            raise ValueError("RISBackend requires solver.backend=ris")
        validate(c)
        return _solve(c)


def far_field(c, d):
    p = c.ris
    r, v, t, u = _reference(c)
    diagonal = np.hypot(p.rows * p.row_pitch_m, p.columns * p.spacing_m)
    limit = 2 * diagonal**2 * c.radio.frequency_hz / C
    tx = float(np.linalg.norm(d["tx_port_m"][t, u] - p.position_m))
    rx = float(np.linalg.norm(d["rx_port_m"][r, v] - p.position_m))
    return {
        "diagonal_m": float(diagonal),
        "fraunhofer_m": float(limit),
        "tx_range_m": tx,
        "rx_range_m": rx,
        "rx_beyond_fraunhofer": bool(rx >= limit),
        "steering_in_near_field": bool(p.mode == "steer" and rx < limit),
    }


def describe(c: SimulationConfig, d: dict) -> dict:
    r, v, t, u = _reference(c)
    axes = ["rx", "rx_port", "tx", "tx_port", "frequency"]
    return {
        "model": "static scalar passive aperture with a single shared state",
        "far_field": far_field(c, d),
        "reference": {
            "tx": c.transmitters[t].name,
            "tx_port": u,
            "rx": c.receivers[r].name,
            "rx_port": v,
        },
        "axes": {
            "h_br": ["frequency", "element"],
            "h_ru": ["frequency", "element"],
            "strategy_dbm": ["strategy", "frequency"],
            "all_h_br": ["tx", "tx_port", "frequency", "element"],
            "all_h_ru": ["rx", "rx_port", "frequency", "element"],
            "mimo_cfr": axes,
            "mimo_direct": axes,
            "mimo_power_dbm": axes,
            "element_response": ["frequency", "element"],
            "coverage_dbm": ["off_or_selected", "location"],
            "reference": axes[:-1],
        },
        "strategies": ["off", "random", "focus1", "focus2", "focus", "selected"],
        "comparison": "First five rows use nominal amplitude and ideal phase shifters. Last row includes all configured hardware effects.",
        "ports": "Exact spherical propagation per port, including when the RT synthetic_array flag is set. No array combining.",
        "power": "One active TX port at configured site power per link, no simultaneous power or interference sum.",
        "frequency": "Absolute phase per frequency. Weather evaluated at carrier. Centre-frequency states fixed over the band and coverage cut.",
        "response": "Global amplitude times static element scale and phase error times ideal phasor or interpolated complex table response.",
        "limits": "Matched scalar polarization. Opaque procedural screens only. No coupling, multiple scattering or full-wave EM. Configured coefficients confer no validation grade.",
        "cost": panel_cost(c),
    }


_LEGACY = {
    "element_m",
    "phase_rad",
    "distance_br_m",
    "distance_ru_m",
    "tau_s",
    "weather_loss_db",
    "h_br",
    "h_ru",
    "direct",
    "offsets_hz",
    "cfr",
    "power_dbm",
    "strategy_cfr",
    "strategy_dbm",
    "coverage_m",
    "coverage_dbm",
}


def verify_panel(c: SimulationConfig, d: dict[str, np.ndarray]) -> None:
    """Independently check field composition, then bind every panel tensor to its inputs."""
    validate_panel(c)
    expected = _solve(c)
    p = c.ris
    legacy_config = (
        len(c.transmitters) == len(c.receivers) == 1
        and c.antenna.rows * c.antenna.columns == 1
        and c.rx_array.rows * c.rx_array.columns == 1
        and c.antenna.pattern == c.rx_array.pattern == "iso"
        and p.response_table is None
        and p.phase_error_rad is None
        and p.amplitude_scale is None
        and p.focus_position_m is None
        and p.target_tx is None
        and p.target_rx is None
    )
    legacy = legacy_config and not (set(expected) - _LEGACY).intersection(d)
    for k, ref in expected.items():
        if legacy and k not in _LEGACY:
            continue
        actual = d.get(k)
        if (
            not isinstance(actual, np.ndarray)
            or actual.shape != ref.shape
            or actual.dtype.kind != ref.dtype.kind
            or not np.allclose(actual, ref, atol=1e-14, rtol=2e-11, equal_nan=False)
        ):
            raise ValueError(f"{k} disagrees with RIS configuration")
    if legacy:
        coefficient = (p.amplitude if p.mode != "off" else 0) * np.exp(1j * d["phase_rad"].ravel())
    else:
        coefficient = d["element_response"]
        if np.any(abs(coefficient) > 1 + 1e-12):
            raise ValueError("element_response violates passivity")
    field = d["direct"] + np.sum(d["h_br"] * coefficient * d["h_ru"], axis=-1)
    if not np.allclose(field, d["cfr"], atol=1e-14, rtol=2e-11):
        raise ValueError("cfr violates coherent sum")
    if not np.allclose(
        d["tau_s"] * C, d["distance_br_m"] + d["distance_ru_m"], atol=1e-10, rtol=2e-12
    ):
        raise ValueError("tau_s violates total path length")
