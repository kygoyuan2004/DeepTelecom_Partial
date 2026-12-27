from __future__ import annotations

import numpy as np

from signal_channel import (
    ChannelPath,
    LinkChannel,
    MultiBaseStationScene,
    TimeVaryingFlatChannel,
    build_training_frames,
    free_space_path,
    orthogonal_pilots,
    qpsk_waveform,
    separate_and_recover,
)


def test_qpsk_round_trip_shape() -> None:
    waveform = qpsk_waveform(10, samples_per_symbol=4, seed=4)
    assert waveform.samples.shape == (40, 1)
    assert waveform.samples.dtype == np.complex64
    assert np.isclose(waveform.duration_s, 40 / 1e6)


def test_link_channel_multipath() -> None:
    x = np.ones(8, dtype=np.complex64)
    channel = LinkChannel([ChannelPath(gain=1.0, delay_samples=0), ChannelPath(gain=0.5, delay_samples=2)], 1e6)
    y = channel.propagate(x)
    assert y.shape == (10,)
    assert np.allclose(y[:2], 1.0)
    assert np.allclose(y[2:8], 1.5)
    assert np.allclose(y[8:], 0.5)


def test_time_varying_flat_channel_interpolates() -> None:
    channel = TimeVaryingFlatChannel(np.array([1 + 0j, 3 + 0j]), 1e6)
    y = channel.propagate(np.ones(5, dtype=np.complex64))
    assert np.allclose(y.real, [1, 1.5, 2, 2.5, 3])


def test_multi_base_station_scene_sums_and_keeps_contributions() -> None:
    scene = MultiBaseStationScene()
    scene.add_link("rx", "a", LinkChannel([ChannelPath(gain=1.0)], 1e6))
    scene.add_link("rx", "b", LinkChannel([ChannelPath(gain=2.0)], 1e6))
    outputs, contributions = scene.propagate({"a": np.ones(4), "b": np.ones(4)}, return_contributions=True)
    assert np.allclose(outputs["rx"], 3.0)
    assert set(contributions["rx"]) == {"a", "b"}


def test_pilot_ls_separation_and_equalization() -> None:
    ids = ["bs_a", "bs_b", "bs_c"]
    payloads = {
        ids[0]: qpsk_waveform(24, samples_per_symbol=1, seed=1).as_1d(),
        ids[1]: qpsk_waveform(24, samples_per_symbol=1, seed=2).as_1d(),
        ids[2]: qpsk_waveform(24, samples_per_symbol=1, seed=3).as_1d(),
    }
    pilots = orthogonal_pilots(3, 8, seed=9)
    frame = build_training_frames(payloads, pilots, source_ids=ids)
    gains = np.array([0.7 + 0.2j, -0.3 + 0.5j, 0.4 - 0.1j])
    received = np.sum(frame["tx_frames"] * gains[:, None], axis=0)
    result = separate_and_recover(received, pilots, source_ids=ids)
    assert result["payloads"].shape == frame["payloads"].shape
    assert np.max(np.abs(result["payloads"] - frame["payloads"])) < 1e-5
    assert result["source_ids"] == ids


def test_free_space_path_geometry() -> None:
    path = free_space_path([0, 0, 0], [30, 0, 0], sample_rate_hz=1e6, carrier_frequency_hz=3.5e9)
    assert path.distance_m == 30.0
    assert path.delay_samples >= 0
    assert path.delay_seconds is not None and path.delay_seconds > 0
    assert abs(path.gain) > 0
