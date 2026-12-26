"""Regression checks at the portable generator's CLI and tensor boundaries."""
from importlib.util import find_spec
import json
import sys

import numpy as np
import pytest

import build_rt_uav_stft_dataset as gen
from weather import WeatherConfig, gas_specific_attenuation, rain_specific_attenuation
from weather.generation import WeatherRun, check_output
from weather.sionna_adapter import RayBundle


KEYS = set("""
signal_clean signal_noisy csi_one_way return_per_scatterer S_complex S_dB f_axis t_axis
positions velocities rotor_centers monostatic_freq_theory weights radii scatterer_type_codes
rotor_ids blade_phase_offsets body_positions body_velocities uav_positions_m uav_velocities_m_s
uav_speeds_m_s uav_ids etoile_control_points_m etoile_path_distance_m path_counts
rt_solved_indices rt_csi_one_way_solved rt_path_counts_solved metadata_json labels_json scene_source
""".split())


def test_fixed_receiver_noise():
    signal = np.full(4096, 2 + 1j)
    noise = gen.add_awgn(signal, 10., np.random.default_rng(42), noise_power=.125) - signal
    assert np.mean(abs(noise)**2) == pytest.approx(.125, rel=.05)
    silent = gen.add_awgn(signal, 10., np.random.default_rng(42), noise_power=0.)
    np.testing.assert_array_equal(silent, signal)


def test_generator_weather_options(tmp_path):
    cfg = {"carrier_frequency_hz": 28e9}
    path = tmp_path / "options.json"
    path.write_text('{"weather":{"enabled":false}}')
    assert WeatherRun.read(path, cfg) is None
    path.write_text('{"weather":{"enabled":true,"polarization_tilt_deg":0},"outdoor":true}')
    assert WeatherRun.read(path, cfg).weather.polarization_tilt_deg == 0
    with pytest.raises(ValueError, match="refracted"):
        WeatherRun.read(path, dict(cfg, rt_refraction=True))


@pytest.mark.skipif(find_spec("sionna") is None, reason="install generator/requirements-weather.txt")
def test_etoile_weather_cli(tmp_path, monkeypatch):
    def run(name, *options):
        root = tmp_path / name
        monkeypatch.setattr(sys, "argv", [
            "generator", "--cpu", "--root", str(root), "--classes", "pitch30_v10",
            "--start-index", "0", "--end-index", "0", "--snapshot-override", "4",
            "--rt-samples-per-src", "8192", "--rt-max-num-paths-per-src", "32768", *options,
        ])
        assert gen.main() == 0
        with np.load(root / "tensors/pitch30_v10/pitch30_v10_0000.npz") as data:
            assert set(data) == KEYS
            return dict(data)

    dry = run("off")
    dry_meta = json.loads(str(dry["metadata_json"]))
    assert "weather_json" not in dry_meta
    assert not (tmp_path / "off/database/weather.json").exists()

    # The propagation switch must not silently change the receiver controls.
    control = tmp_path / "control.json"
    control.write_text('{"weather":{"enabled":false},"noise_power":0,"stft_reference_db":-175}')
    quiet = run("quiet", "--weather-config", str(control))
    np.testing.assert_array_equal(quiet["signal_clean"], dry["signal_clean"])
    np.testing.assert_array_equal(quiet["signal_noisy"], quiet["signal_clean"])
    meta = json.loads(str(quiet["metadata_json"]))
    assert meta["noise_snr_db"] is None
    assert json.loads(meta["weather_json"])["noise_mode"] == "noiseless"
    run("quiet", "--weather-config", str(control), "--resume")

    # Keep the actual RT solver. Check each complex ray before coherent summation.
    original = RayBundle.apply
    observed = []

    def inspect(rays, *args, **kwargs):
        channel = original(rays, *args, **kwargs)
        observed.append(rays)
        a = channel.a
        assert np.any(np.abs(rays.elevations_deg) > 1)
        gamma = gas_specific_attenuation(rays.frequency_hz) + rain_specific_attenuation(
            rays.frequency_hz, 25., rays.elevations_deg, 90.)
        loss_db = (gamma * rays.lengths_m).sum(-1) / 1000.
        expected = np.where(rays.valid[..., None], rays.a * 10**(-loss_db[..., None]/20.), 0.)
        np.testing.assert_allclose(a, expected, rtol=2e-6)
        live = rays.a != 0
        np.testing.assert_allclose(np.angle(a[live] / rays.a[live]), 0., atol=2e-7)
        return channel

    monkeypatch.setattr(RayBundle, "apply", inspect)
    path = tmp_path / "weather.json"
    params = dict(weather=dict(enabled=True, rain_rate_mm_h=25.), outdoor=True,
                  noise_power=1e-22, stft_reference_db=-175.)
    path.write_text(json.dumps(params))
    options = ["--weather-config", str(path)]
    wet = run("rain", *options)
    metadata = json.loads(str(wet["metadata_json"]))
    settings = json.loads(metadata["weather_json"])
    assert settings["weather"]["polarization_tilt_deg"] == 90.
    assert settings["noise_mode"] == "fixed_power"
    power = np.mean(abs(wet["signal_clean"])**2)
    assert metadata["noise_snr_db"] == pytest.approx(10*np.log10(power/params["noise_power"]))
    # Same seed and trajectory. Only the receiver noise scale should change.
    dry_noise = np.mean(abs(dry["signal_clean"])**2) / 10**(dry_meta["noise_snr_db"]/10.)
    np.testing.assert_allclose((dry["signal_noisy"] - dry["signal_clean"]) / np.sqrt(dry_noise),
                               (wet["signal_noisy"] - wet["signal_clean"]) / np.sqrt(params["noise_power"]))
    for key in ("positions", "weights", "path_counts"):
        np.testing.assert_array_equal(wet[key], dry[key])
    raw = [b.a[:, 0, 0, 0, :, 0].sum(-1, dtype=np.complex128) for b in observed]
    np.testing.assert_allclose(dry["csi_one_way"], raw, rtol=2e-6)
    assert np.any(wet["csi_one_way"] != dry["csi_one_way"])
    returns = wet["weights"] * wet["csi_one_way"]**2
    np.testing.assert_allclose(wet["return_per_scatterer"], returns, rtol=1e-6)
    np.testing.assert_allclose(wet["signal_clean"], wet["return_per_scatterer"].sum(1))

    db = tmp_path / "rain/database"
    before = (db / "manifest.jsonl").read_bytes()
    params["weather"]["rain_rate_mm_h"] = 25  # Same physical setting as 25.0.
    path.write_text(json.dumps(params))
    run("rain", *options, "--resume")
    assert len(observed) == 4
    assert (db / "manifest.jsonl").read_bytes() == before
    # Recover a completed tensor if the last CSV write preceded the JSONL write.
    (db / "manifest.jsonl").write_bytes(b"")
    run("rain", *options, "--resume")
    recovered = json.loads((db / "manifest.jsonl").read_text(encoding="utf8"))
    assert recovered == json.loads(before)
    # Pre-fix resumes could convert all JSON scalars to strings via DictReader.
    legacy = {key: str(value) for key, value in recovered.items()}
    (db / "manifest.jsonl").write_text(json.dumps(legacy) + "\n", encoding="utf8")
    run("rain", *options, "--resume")
    assert json.loads((db / "manifest.jsonl").read_text(encoding="utf8")) == recovered
    with pytest.raises(ValueError, match="weather-config"):
        run("rain", "--resume")
    with pytest.raises(ValueError, match="empty"):
        run("off", *options, "--resume")
    path.write_text(json.dumps(dict(params, noise_power=2e-22)))
    with pytest.raises(ValueError, match="identical"):
        run("rain", *options, "--resume")

    (db / "weather.json").rename(db / "missing-marker.json")
    with pytest.raises(ValueError, match="weather"):
        run("rain", "--resume")
    assert json.loads((db / "manifest.jsonl").read_text(encoding="utf8")) == recovered


def test_nested_weather_config_is_not_silently_ignored(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "wrong.yaml"
    original = (gen.PROJECT_ROOT / "config/etoile.yaml").read_text(encoding="utf8")
    cfg.write_text(original + "\nweather:\n  enabled: true\n  rain_rate_mm_h: 25\n", encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["generator", "--config", str(cfg), "--root", str(tmp_path)])
    with pytest.raises(SystemExit):
        gen.main()
    assert "--weather-config" in capsys.readouterr().err
    assert not (tmp_path / "database").exists()


def test_fixed_noise_and_absolute_stft():
    pytest.importorskip("scipy.signal")
    # Use the production noise source and STFT, not a second simulation chain.
    x = np.exp(2j*np.pi*np.arange(128)/12)
    def noise(signal):
        return gen.add_awgn(signal, 0, np.random.default_rng(42), noise_power=.125) - signal
    np.testing.assert_allclose(noise(x), noise(.1*x))
    z = gen.compute_stft(x, 20000, 48, 36, 512)[2]
    scaled = gen.compute_stft(.1*x, 20000, 48, 36, 512)[2]
    np.testing.assert_allclose(scaled, .1*z, atol=1e-8, rtol=2e-6)


def test_receiver_only_options(tmp_path):
    path = tmp_path / "control.json"
    path.write_text('{"weather":{"enabled":false},"stft_reference_db":-175}')
    assert WeatherRun.read(path, {"rt_refraction": True}).stft_reference_db == -175
    path.write_text('{"weather":{"enabled":false},"noise_power":1e-22}')
    assert WeatherRun.read(path, {}).noise_mode == "fixed_power"
    path.write_text('{"weather":{"enabled":false},"noise_power":-1}')
    with pytest.raises(ValueError, match="non-negative"):
        WeatherRun.read(path, {})


@pytest.mark.parametrize("asset", ["scene_xml_path", "calibrated_materials_json"])
def test_resume_uses_asset_content(tmp_path, asset):
    cfg = dict(weather_run=WeatherRun(WeatherConfig(enabled=True), True), num_snapshots=64)
    root = tmp_path / "output"
    for directory in ("original", "relocated"):
        path = tmp_path / directory / "asset"
        path.parent.mkdir()
        path.write_bytes(b"original")
        cfg[asset] = str(path)
        check_output(root, cfg, directory == "relocated", None)
    signature = json.loads((root / "database/weather.json").read_text())
    assert str(tmp_path) not in str(signature)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="identical"):
        check_output(root, cfg, True, None)


@pytest.mark.parametrize("conflict", [
    "manifest", "csv", "tensor", "missing_csv", "missing_tensor", "missing_field",
])
def test_resume_rejects_inconsistent_records_before_writing(tmp_path, monkeypatch, conflict):
    path = tmp_path / "options.json"
    path.write_text('{"weather":{"enabled":true},"outdoor":true}')
    monkeypatch.setattr(sys, "argv", [
        "generator", "--root", str(tmp_path), "--weather-config", str(path),
        "--snapshot-override", "64", "--max-new-samples", "0", "--resume",
    ])
    assert gen.main() == 0
    db = tmp_path / "database"
    row = dict(sample_id="case", class_id="pitch30_v10", num_snapshots=64, random_seed=42,
               tensor_path="tensors/pitch30_v10/case.npz", sample_elapsed_s=1.,
               weather_json=WeatherRun.read(path, {"carrier_frequency_hz": 28e9}).metadata())
    gen.write_rt_manifest(db / "manifest.jsonl", [dict(row, num_snapshots=32) if conflict == "manifest" else row])
    if conflict == "missing_csv":
        (db / "metadata.csv").unlink()
    else:
        gen.write_rt_metadata_csv(db / "metadata.csv", [dict(row, random_seed=41) if conflict == "csv" else row])
    if conflict != "missing_tensor":
        tensor = dict(row, num_snapshots=32) if conflict == "tensor" else row.copy()
        tensor.pop("sample_elapsed_s")
        if conflict == "missing_field":
            tensor.pop("num_snapshots")
        np.savez(tmp_path / row["tensor_path"], metadata_json=json.dumps(tensor))
    before = {p: p.read_bytes() for p in db.iterdir()}
    with pytest.raises(ValueError, match="(?i)metadata|tensor|manifest|CSV"):
        gen.main()
    assert {p: p.read_bytes() for p in db.iterdir()} == before
