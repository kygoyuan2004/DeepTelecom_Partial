from dataclasses import replace
from importlib.util import find_spec
import numpy as np
import pytest

from weather import WeatherConfig, apply_weather_to_cir, extract_cir, specific_attenuation
from weather.sionna_adapter import C, RayBundle, attenuate, cpu_runtime

CFG = WeatherConfig(enabled=True, rain_rate_mm_h=25., elevation_mode="fixed")
requires_rt = pytest.mark.skipif(find_spec("sionna") is None, reason="install generator/requirements-weather.txt")


def make_scene(tx, receivers, filename=None, *, polarization="H", cols=1):
    rt = cpu_runtime()
    scene = rt.load_scene(filename, merge_shapes=False)
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=cols, pattern="iso", polarization=polarization)
    scene.add(rt.Transmitter("tx", position=tx))
    for i, pos in enumerate(receivers):
        scene.add(rt.Receiver(f"rx{i}", position=pos))
    return scene


def solve(scene, *, depth=0, synthetic=True):
    solver = cpu_runtime().PathSolver()
    solver.loop_mode = "evaluated"
    return solver(scene, max_depth=depth, los=True, specular_reflection=depth > 0,
                  refraction=False, diffuse_reflection=False, diffraction=False,
                  samples_per_src=32768, max_num_paths_per_src=32768,
                  synthetic_array=synthetic, seed=42)


def test_power_and_monostatic():
    a = np.array([1+2j, 2-3j])
    np.testing.assert_allclose(attenuate(a, 20), .1*a)
    np.testing.assert_allclose(abs(attenuate(a, 20))**2, .01*abs(a)**2)
    result = apply_weather_to_cir(a, np.array([100., 200.])/C, 28e9, CFG, outdoor=True)
    np.testing.assert_allclose(np.angle(result.a), np.angle(a))
    np.testing.assert_allclose(-10*np.log10(abs(result.a**2 / a**2)**2), 2*result.loss.total)
    # Destructive interference can weaken after weighting.
    a = np.array([1., -1.], complex)
    assert abs(attenuate(a, [0., 20.]).sum()) > abs(a.sum())


def test_padding_and_off():
    a = np.ones((1, 2, 1, 4, 5, 3), dtype=np.complex64)
    tau = np.array([[[1e-6, -1, np.nan, np.inf, 2e-6]]])
    mask = np.array([[[True, True, True, True, False]]])
    off = apply_weather_to_cir(a, tau, 28e9, WeatherConfig(), valid=mask)
    np.testing.assert_array_equal(off.a, a)
    np.testing.assert_array_equal(off.tau, tau)
    expected = np.broadcast_to([1., -1j], a.shape[:-2] + (a.shape[-1], 2))
    np.testing.assert_allclose(off.cfr([0., 250e3]), expected, atol=1e-12)
    out = apply_weather_to_cir(a, tau, 28e9, CFG, valid=mask, outdoor=True)
    assert out.a.dtype == a.dtype and out.a.shape == a.shape
    assert np.all(out.a[..., 1:, :] == 0)
    assert np.isfinite(out.loss.total).all() and np.isfinite(out.cfr([0, 1e3])).all()
    np.testing.assert_array_equal(out.tau, tau)
    with pytest.raises(ValueError, match="fixed"):
        apply_weather_to_cir(a, tau, 28e9, replace(CFG, elevation_mode="auto"), outdoor=True)
    with pytest.raises(ValueError, match="outdoor"):
        apply_weather_to_cir(a, tau, 28e9, CFG)
    empty = apply_weather_to_cir(a[..., :0, :], tau[..., :0], 28e9, CFG, outdoor=True)
    assert empty.a.size == 0 and not np.any(empty.cfr([0.]))


def test_segment_exposure_and_direction():
    b = RayBundle(np.ones((1, 3), complex), np.array([30. / C]), 28e9,
                  np.array([True]), np.array([[10., 20.]]), np.array([[90., 0.]]), True)
    cfg = replace(CFG, elevation_mode="auto", liquid_water_density_g_m3=.5)
    with pytest.raises(ValueError):
        b.apply(cfg, outdoor=True)
    r = b.apply(cfg, exposure=(1., [1., 0.], [0., 1.]))
    g = specific_attenuation(28e9, cfg, elevation_deg=[90., 0.])
    np.testing.assert_allclose(r.loss.total, g.gas[0]*.03 + g.rain[0]*.01 + g.fog[1]*.02)
    assert np.all(r.a == r.a[0, 0])


def test_delay_only_path_exposure_and_cfr():
    a = np.array([1j, 1.], complex)
    tau = np.array([100., 200.]) / C
    h = apply_weather_to_cir(a, tau, 28e9, CFG, exposure=(1, [1, 0], 1))
    np.testing.assert_allclose(h.loss.rain, [specific_attenuation(28e9, CFG).rain*.1, 0])
    np.testing.assert_allclose(h.cfr([0, 2e6]),
                               [[h.a.sum(), (h.a*np.exp(-2j*np.pi*tau*2e6)).sum()]])
    with pytest.raises(ValueError):
        apply_weather_to_cir(a, tau[:1], 28e9, CFG, outdoor=True)


@pytest.mark.parametrize("synthetic", [True, False])
@requires_rt
def test_rt_mimo_and_cfr(synthetic):
    rt = cpu_runtime()
    scene = make_scene([0, 0, 2], [[10, 0, 2], [0, 30, 1]], polarization="VH", cols=2)
    scene.add(rt.Transmitter("second", position=[0, 0, 5]))
    p = solve(scene, synthetic=synthetic)
    b = extract_cir(p, scene, num_time_steps=3)
    assert b.a.shape == (2, 4, 2, 4, 1, 3)
    np.testing.assert_allclose(b.lengths_m[..., 0], b.tau*C, rtol=2e-6)
    np.testing.assert_array_equal(b.lengths_m[..., 1:], 0.)
    raw = b.apply()
    np.testing.assert_array_equal(raw.a, p.cir(num_time_steps=3, normalize_delays=False,
                                               out_type="numpy")[0])
    f = [0., 1e5]
    np.testing.assert_allclose(raw.cfr(f), p.cfr(f, normalize_delays=False, normalize=False,
                                                  num_time_steps=3, out_type="numpy"),
                               rtol=1e-5, atol=1e-10)
    wet = b.apply(CFG, outdoor=True)
    assert wet.a.shape == b.a.shape and wet.a.dtype == b.a.dtype
    assert np.sum(abs(wet.a)**2) < np.sum(abs(b.a)**2)
    np.testing.assert_array_equal(raw.tau, wet.tau)
    scene.frequency = 28e9
    with pytest.raises(ValueError, match="frequency changed"):
        extract_cir(p, scene)


@requires_rt
@pytest.mark.parametrize("synthetic", [True, False])
def test_empty_real_rt(synthetic):
    rt = cpu_runtime()
    scene = make_scene([0, 0, 1], [[0, 0, -1]], rt.scene.simple_reflector,
                       polarization="VH", cols=2)
    b = extract_cir(solve(scene, synthetic=synthetic), scene)
    assert not b.valid.any()
    for result in (b.apply(), b.apply(CFG, outdoor=True)):
        assert result.a.shape == (1, 4, 1, 4, 0, 1)
        np.testing.assert_array_equal(result.cfr([0.]), np.zeros((1, 4, 1, 4, 1, 1)))


@requires_rt
def test_free_space_path_loss():
    distances = np.array([10., 50., 100., 200., 500., 1000., 2000.])
    scene = make_scene([0, 0, 2], [[float(x), 0, 2] for x in distances])
    cfg = replace(CFG, liquid_water_density_g_m3=.5)
    for ghz in (3.5, 28, 60, 100, 140):
        scene.frequency = ghz * 1e9
        rays = extract_cir(solve(scene), scene)
        assert rays.valid.all()
        np.testing.assert_allclose(rays.tau.ravel()*C, distances, rtol=1e-6)
        wet = rays.apply(cfg, outdoor=True)
        fspl = 20*np.log10(4*np.pi*distances*rays.frequency_hz/C)
        extra = specific_attenuation(rays.frequency_hz, cfg).total*distances/1000
        measured = -20*np.log10(abs(wet.a.ravel().astype(complex)))
        np.testing.assert_allclose(measured, fspl + extra, atol=.001, rtol=0)


@requires_rt
@pytest.mark.parametrize("synthetic", [True, False])
def test_ground_reflection(synthetic):
    scene = make_scene([-3, 0, 4], [[3, 0, 4]], cpu_runtime().scene.simple_reflector)
    scene.frequency = 28e9
    paths = solve(scene, depth=2, synthetic=synthetic)
    rays = extract_cir(paths, scene)
    cfg = WeatherConfig(enabled=True, rain_rate_mm_h=25., liquid_water_density_g_m3=.5)
    wet = rays.apply(cfg, outdoor=True)
    order = np.argsort(rays.tau.ravel())
    # Plane z=0. The image-source path has two 5 m legs, with each elevation
    # contributing the same rain attenuation by symmetry.
    np.testing.assert_allclose(rays.lengths_m.reshape(-1, 3)[order],
                               [[6., 0., 0.], [5., 5., 0.]], atol=1e-5)
    # The second physical leg of the reflection is exposed. LOS has no second leg.
    partial = rays.apply(cfg, exposure=(0., [0., 1., 0.], 0.))
    np.testing.assert_allclose(partial.loss.rain.ravel()[order],
                               [0., wet.loss.rain.ravel()[order[1]] / 2], rtol=5e-6)
    np.testing.assert_allclose(wet.tau.ravel()[order]*C, [6, 10], rtol=2e-6)
    angles = [0., np.rad2deg(np.arctan2(4, 3))]
    theory = specific_attenuation(rays.frequency_hz, cfg, elevation_deg=angles).total * [.006, .010]
    expected = rays.a.ravel()[order] * 10**(-theory/20)
    np.testing.assert_allclose(wet.a.ravel()[order], expected, rtol=2e-6)
    np.testing.assert_allclose(wet.cfr([0.]), expected.sum(), rtol=2e-6)
