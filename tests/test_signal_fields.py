import numpy as np

from deeptelecom.catalog import preset
from deeptelecom.signal_fields import links


def test_links_emits_absolute_toa_and_tdoa():
    config = preset("signal")
    tau = np.asarray(
        [
            [[0.2e-6, 0.4e-6], [0.3e-6, 0.5e-6]],
            [[0.25e-6, 0.45e-6], [0.35e-6, 0.55e-6]],
        ]
    )
    raw = {
        "tau_s": tau,
        "valid": np.ones_like(tau, dtype=bool),
        "cir": np.ones((2, 1, 2, 1, 2), dtype=complex),
        "a_raw": np.ones((2, 1, 2, 1, 2), dtype=complex),
        "weather_loss_db": np.zeros_like(tau),
    }
    data, _ = links(config, raw)
    assert np.allclose(data["toa_s"], [[0.2e-6, 0.3e-6], [0.25e-6, 0.35e-6]])
    assert np.allclose(data["tdoa_s"], [[0.0, 0.1e-6], [0.0, 0.1e-6]])
    assert data["toa_valid"].all()

