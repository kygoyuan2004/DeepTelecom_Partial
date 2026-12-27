"""Narrowband ray tracing, port-aware complex responses and path statistics."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np

from .config import CITIES, SimulationConfig
from .scenes import inspect_xml, write_room
from .weather import loss_db

ChannelData = dict[str, np.ndarray]
C = 299792458.0


class SolverBackend(Protocol):
    def solve(self, config: SimulationConfig, local=None) -> ChannelData: ...


def offsets(r):
    if r.offsets_hz is not None:
        return np.asarray(r.offsets_hz)
    return (np.arange(r.subcarriers) - r.subcarriers // 2) * r.bandwidth_hz / r.subcarriers


def db(x):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(x)


def rt_runtime(device):
    if device == "gpu":
        import mitsuba as mi

        mi.set_variant("cuda_ad_mono_polarized")
        import sionna.rt as rt
    else:
        dll = Path(sys.executable).with_name("LLVM-C.dll")
        if os.name == "nt" and dll.is_file():
            os.environ.setdefault("DRJIT_LIBLLVM_PATH", str(dll))
        from .weather.sionna_adapter import cpu_runtime

        rt = cpu_runtime()
    import mitsuba as mi

    expected = "cuda_ad_mono_polarized" if device == "gpu" else "llvm_ad_mono_polarized"
    if mi.variant() != expected:
        raise RuntimeError("Mitsuba variant changed. Run different devices in separate processes.")
    return rt


class SionnaBackend:
    def solve(self, c, local=None, *, trace=None):
        from .config import validate
        from .weather.sionna_adapter import extract_cir

        if c.solver.backend != "sionna":
            raise ValueError("SionnaBackend requires solver.backend=sionna")
        validate(c, local_scene=local, execution=True)

        s = c.solver
        rt = rt_runtime(s.device)
        with TemporaryDirectory() as folder:
            sid = c.scene.id
            if sid in CITIES:
                scene = rt.load_scene(getattr(rt.scene, sid))
            elif sid == "local":
                if inspect_xml(local.path) != local:
                    raise ValueError("stale asset")
                scene = rt.load_scene(str(local.path), merge_shapes=False)
            elif sid == "outdoor" and not c.scene.surfaces:
                scene = rt.load_scene()
            else:
                scene = rt.load_scene(str(write_room(c.scene, folder)))
        scene.frequency = c.radio.frequency_hz
        scene.bandwidth = c.radio.bandwidth_hz
        if sid in CITIES:
            from .rt_materials import city_objects, fix_city_materials

            reference = fix_city_materials(scene, sid, c.radio.frequency_hz)
            if trace is not None:
                trace.update(material_reference=reference, object_map=city_objects(scene))

        def array(a):
            return rt.PlanarArray(
                num_rows=a.rows,
                num_cols=a.columns,
                vertical_spacing=a.vertical_spacing_lambda,
                horizontal_spacing=a.horizontal_spacing_lambda,
                pattern=a.pattern,
                polarization=a.polarization,
            )

        scene.tx_array = array(c.antenna)
        scene.rx_array = array(c.rx_array)
        for tx in c.transmitters:
            scene.add(
                rt.Transmitter(
                    tx.name,
                    tx.position_m,
                    orientation=tx.orientation_rad,
                    velocity=tx.velocity_m_s,
                    power_dbm=c.radio.power_dbm if tx.power_dbm is None else tx.power_dbm,
                )
            )
        for rx in c.receivers:
            scene.add(
                rt.Receiver(
                    rx.name, rx.position_m, orientation=rx.orientation_rad, velocity=rx.velocity_m_s
                )
            )
        p = rt.PathSolver(deterministic=s.deterministic)(
            scene,
            max_depth=s.max_depth,
            max_num_paths_per_src=s.max_paths,
            samples_per_src=s.samples,
            synthetic_array=True,
            los=c.propagation.los,
            specular_reflection=c.propagation.specular,
            diffuse_reflection=False,
            refraction=False,
            diffraction=False,
            seed=c.seed,
        )
        if p.valid.shape[-1] > s.padded_paths:
            raise ValueError("solved path tensor exceeds the per-link output budget")
        rays = extract_cir(p, scene)
        mask = rays.valid
        raw = dict(
            valid=mask,
            tau_s=np.where(mask, rays.tau, 0.0).astype(float),
            a_raw=np.where(mask[:, None, :, None, :], rays.a[..., 0], 0),
            lengths_m=rays.lengths_m,
            elevations_deg=rays.elevations_deg,
        )
        for k in [
            "interactions",
            "objects",
            "vertices",
            "theta_t",
            "theta_r",
            "phi_t",
            "phi_r",
            "doppler",
        ]:
            raw[k] = getattr(p, k).numpy().copy()
        return raw


def response(c, raw):
    tau = raw["tau_s"]
    ok = raw["valid"]
    loss = (
        loss_db(c.weather, c.radio.frequency_hz, raw["lengths_m"], raw["elevations_deg"]).sum(-1)
        if ok.any() and c.weather.enabled
        else np.zeros_like(tau)
    )
    a = raw["a_raw"].astype(complex) * 10 ** (-loss[:, None, :, None, :] / 20)
    f = offsets(c.radio)
    H = np.einsum("ritjp,rtpf->ritjf", a, np.exp(-2j * np.pi * tau[..., None] * f))
    pdp = (abs(a) ** 2).mean(axis=(1, 3))
    gain = pdp.sum(-1)
    powers = np.array(
        [t.power_dbm if t.power_dbm is not None else c.radio.power_dbm for t in c.transmitters]
    )
    power = db(gain) + powers
    first = np.min(np.where(ok, tau, np.inf), axis=-1, initial=np.inf)
    strongest = (
        np.take_along_axis(tau, pdp.argmax(-1)[..., None], -1)[..., 0]
        if tau.shape[-1]
        else first.copy()
    )
    return dict(
        weather_loss_db=loss,
        cir=a,
        offsets_hz=f,
        cfr=H,
        pdp=pdp,
        coherent_gain=abs(H) ** 2,
        path_gain_db=db(gain),
        path_loss_db=-db(gain),
        power_dbm=power,
        detected=ok.any(-1),
        relative_tau_s=np.where(ok, tau - first[..., None], 0.0),
        first_tau_s=np.where(ok.any(-1), first, 0.0),
        strongest_tau_s=np.where(ok.any(-1), strongest, 0.0),
        best_gain_tx=np.where(gain.max(-1) > 0, gain.argmax(-1), -1),
        best_power_tx=np.where(gain.max(-1) > 0, power.argmax(-1), -1),
    )
