import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signal_channel import (  # noqa: E402
    artifact_from_cir,
    cir_to_cfr,
    cir_samples_to_cfr,
    load_sionna_artifact,
    save_sionna_artifact,
)
from signal_channel.sionna_adapter import _extract_sionna_link_array  # noqa: E402


class SionnaAdapterTests(unittest.TestCase):
    def test_cir_to_cfr(self):
        gains = np.asarray([1.0 + 0j, 0.5 + 0.0j])
        delays = np.asarray([0.0, 2e-6])
        freqs = np.asarray([0.0, 250e3])
        cfr = cir_to_cfr(gains, delays, freqs)
        np.testing.assert_allclose(cfr[0], 1.5)
        np.testing.assert_allclose(cfr[1], 0.5, atol=1e-12)

    def test_time_varying_path_channel(self):
        artifact = artifact_from_cir(
            np.asarray([[1.0 + 0j, 0.2 + 0j], [0.5 + 0j, 0.1 + 0j]]),
            np.asarray([0.0, 1.0]),
            sample_rate_hz=1.0,
            tx_id="bs-001",
            rx_id="point-001",
        )
        y = artifact.channel().apply(np.asarray([1.0 + 0j, 2.0 + 0j]), output_length=3)
        np.testing.assert_allclose(y, [1.0, 1.2, 0.2])

    def test_load_npz_path_resolved_and_cfr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sionnaem.npz"
            np.savez(path, path_gains=np.asarray([1.0 + 0j, 0.25 + 0j]), path_delays_s=np.asarray([0.0, 1e-6]), sample_rate_hz=1e6)
            artifact = load_sionna_artifact(path, tx_id="bs-001", rx_id="rx-001")
            self.assertIsNotNone(artifact.link)
            self.assertEqual(len(artifact.link.paths), 2)
            self.assertEqual(artifact.link.paths[1].delay_samples, 1)

    def test_save_replay_artifact(self):
        artifact = artifact_from_cir(np.asarray([1.0 + 0j]), np.asarray([0.0]), sample_rate_hz=1e6,
                                     tx_id="bs", rx_id="rx")
        with tempfile.TemporaryDirectory() as tmp:
            path = save_sionna_artifact(Path(tmp) / "artifact.npz", artifact)
            replay = load_sionna_artifact(path, tx_id="bs", rx_id="rx")
            self.assertIsNotNone(replay.link)
            self.assertEqual(replay.link.paths[0].delay_samples, 0)

    def test_uniform_cir_fft(self):
        freqs, cfr = cir_samples_to_cfr(np.asarray([1.0 + 0j, 0.0 + 0j, 0.5 + 0j]), sampling_rate_hz=1e6, n_fft=4)
        self.assertEqual(freqs.shape, (4,))
        np.testing.assert_allclose(cfr[0], 1.5)

    def test_fractional_cir_delay_is_propagated(self):
        artifact = artifact_from_cir(
            np.asarray([1.0 + 0j]),
            np.asarray([0.5e-6]),
            sample_rate_hz=1e6,
            tx_id="bs",
            rx_id="rx",
        )
        output = artifact.channel().propagate(np.asarray([1.0 + 0j]))
        np.testing.assert_allclose(output[:2], [0.5, 0.5], atol=1e-6)

    def test_extracts_nonzero_tx_from_sionna_cir_layout(self):
        values = np.zeros((2, 1, 2, 1, 3, 1), dtype=np.complex64)
        values[1, 0, 1, 0, :, 0] = [1.0, 2.0, 3.0]
        extracted = _extract_sionna_link_array(values, rx_index=1, tx_index=1)
        np.testing.assert_allclose(extracted, [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
