"""Downstream admission from verified channel matrices and rotating-blade returns."""

from __future__ import annotations

import numpy as np

from .config import JointConfig

# Relative tolerance agrees with the receiver. Absolute cutoff is on physical CFR.
_MIN_GAIN = 1e-12
_MIN_CHANGE = 1e-8


def _full_column(a, absolute):
    from .receiver import RCOND

    if a.shape[-2] < a.shape[-1]:
        return False
    sv = np.linalg.svd(a, compute_uv=False)
    return bool(np.all(sv[..., -1] > np.maximum(absolute, RCOND * sv[..., 0])))


def _channel_uses(d, config):
    h = d.get("mimo_cfr", d["cfr"])
    if h.ndim not in (5, 7) or not h.size or not np.isfinite(h).all():
        return []
    # (..., rx, rx_port, bs, tx_port, tone) -> (..., rx, tone, rx_port, bs, tx_port).
    h = np.moveaxis(h, -1, -4)
    nr, bs, nt = h.shape[-3:]
    if not _full_column(np.swapaxes(h, -3, -2), _MIN_GAIN):
        return []
    uses = ["single-link-equalization"]
    streams = bs * nt
    zf = nr >= streams and _full_column(h.reshape(*h.shape[:-2], streams), _MIN_GAIN)
    joint = isinstance(config, JointConfig)
    if joint and zf:
        # Relative rank after unequal per-BS transmit powers, as seen by the QPSK receiver.
        weighted = h * 10 ** (d["power_dbm"][:, None] / 20)
        zf = _full_column(weighted.reshape(*h.shape[:-2], streams), 0.0)
    if zf:
        uses.append("equalization")
    if joint and "rx_grid_sqrt_mw" in d:
        # Same per-UE budget as receiver._process. This grant is for perfect CSI.
        tones = h.shape[0] * h.shape[1] * h.shape[3]
        products = tones * nr * streams
        if (
            tones * nt > 131072
            or tones * nr * config.symbols_per_frame + products > 4_000_000
            or products * min(nr, streams) > 128_000_000
        ):
            return uses
        if zf:
            uses.append("zf")
        if zf or config.noise_dbm is not None:
            uses.append("mmse")
    return uses


def _blade_geometry(targets, rate, seed, locked):
    """A control holds each rotor at its initial body-frame angle, preserving attitude motion."""
    from scipy.spatial.transform import Rotation

    from .uav.point import _kinematics

    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    out = []
    for u in targets:
        g = _kinematics(u, rate, phase)
        g["scatterer_weight"][0] = 0.0  # Keep only blade scattering.
        if locked:
            angles = np.column_stack([g[k + "_rad"] for k in ("yaw", "pitch", "roll")])
            rotation = Rotation.from_euler("ZYX", angles).as_matrix()
            pos = g["trajectory_m"]
            initial = (g["scatterer_m"][0] - pos[0]) @ rotation[0]
            # Only positions enter the coherent radar field calculation.
            g["scatterer_m"] = pos[:, None, :] + initial @ rotation.swapaxes(-2, -1)
        out.append((u, g))
    return out


def _blade_echo(d, c, targets, locked):
    """Re-evaluate only the monostatic return. Use the actual scene and panel commands."""
    if isinstance(c, JointConfig):
        from .joint_city import overlay
        from .joint_fields import radar, station_tracks

        geo = _blade_geometry(targets, c.radar_rate_hz, c.link.seed, locked)
        stations = station_tracks(c, c.motion)
        echoes = []
        with overlay(c):
            for i, fc in enumerate(d["carrier_hz"]):
                result = radar(c, fc, stations, geo)
                if c.radar_panel:
                    from .joint_cooperative import cooperative

                    cooperative(c, i, stations, geo, d, result)
                echoes.append(result["echo"])
        return np.stack(echoes)
    from .uav.links import combine, links
    from .uav.point import _layout

    layout = _layout(c)
    geo = _blade_geometry(targets, c.radio.sample_rate_hz, c.seed, locked)
    return combine(sum(links(c, g, layout)["echo_ports"] for _, g in geo))


def _change(z):
    return np.max(abs(z - z[..., :1]), axis=-1)


def _micro(d, config):
    if config is None or config.uav is None or "echo" not in d:
        return False
    y = d["echo"]
    active = [
        u
        for u in (config.uav, *config.companions)
        if u.blade_weight > 0 and u.name not in getattr(config, "point_rcs_m2", {})
    ]
    if not active or not np.any(_change(y) > 0):
        return False
    moving = _blade_echo(d, config, active, False)
    locked = _blade_echo(d, config, active, True)
    threshold = _MIN_CHANGE * np.maximum.reduce(
        [np.max(abs(x), axis=-1) for x in (y, moving, locked)]
    )
    # Require a nonzero observed spectrum and dynamic blade contribution on the SAME trace.
    has_spectrum = np.any(d["stft"] != 0, axis=(-2, -1))
    return bool(
        np.any(
            has_spectrum
            & (_change(y) > threshold)
            & (_change(moving) > threshold)
            & (_change(moving - locked) > threshold)
        )
    )


def available_uses(d, config=None):
    uses = ["inspect"]
    if "power_dbm" in d or "coherent_power_dbm" in d:
        uses.extend(("power", "coverage"))
    if "cfr" in d:
        uses.append("cfr")
        uses.extend(_channel_uses(d, config))
    if "echo" in d and d["echo"].shape[-1] > 5 and np.any(d["echo"]):
        uses.append("echo")
    if "stft" in d and d["stft"].size and np.isfinite(d["stft"]).all():
        uses.append("stft")
        if _micro(d, config):
            uses.append("micro-doppler")
    return uses


_ALIASES = {
    "波形恢复": "coded-recovery",
    "导频估计": "pilot-estimation",
    "IQ": "iq",
    "接收波形": "iq",
    "功率": "power",
    "采样点覆盖": "coverage",
    "覆盖": "coverage",
    "频响": "cfr",
    "均衡": "equalization",
    "单链路均衡": "single-link-equalization",
    "联合迫零": "zf",
    "联合MMSE": "mmse",
    "ZF": "zf",
    "MMSE": "mmse",
    "微多普勒": "micro-doppler",
    "STFT": "stft",
    "时频谱": "stft",
    "回波预测": "echo",
    "检查": "inspect",
}
_REASONS = {
    "iq": "Static unspread and coded IQ streams, including per-station contributions and noise",
    "coded-recovery": "Known spreading codes, timing and identifiable training at every receiver. No blind separation claim",
    "pilot-estimation": "Every receiver passed the delayed pilot design rank check",
    "equalization": "Every sampled matrix across all simultaneous BS columns has full column rank",
    "single-link-equalization": "Each isolated BS matrix is full column rank. Other simultaneous BS signals are excluded",
    "zf": "Joint grid with perfect CSI and full column rank across all BS streams",
    "mmse": "Joint grid with perfect CSI, full-rank desired links and known noise. With no noise all streams are separable",
    "micro-doppler": "At least one observed trace has dynamic blade scattering distinct from locked rotors",
    "stft": "Finite spectrum available for inspection, including silent or unmodulated traces",
    "coverage": "Sampled links only, including undetected power. No spatial extrapolation",
}


def decide(purpose, arms):
    use = _ALIASES.get(purpose, purpose)
    if all(use in row for row in arms):
        return True, _REASONS.get(use, "Simulation data present for all requested arms")
    if use in ("校准", "实网部署", "calibration", "deployment", "externally_validated"):
        return False, "No independent hardware evidence, calibration grade or deployment approval"
    if use == "micro-doppler":
        return False, "A spectrum alone cannot establish a dynamic rotating-blade contribution"
    if use in ("equalization", "single-link-equalization", "zf", "mmse"):
        return (
            False,
            "Required channel rank, known variance, receiver grid or resource conditions not met",
        )
    return False, "Unknown purpose or required data missing in one or more arms"
