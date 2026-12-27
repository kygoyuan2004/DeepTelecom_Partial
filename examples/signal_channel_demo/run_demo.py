#!/usr/bin/env python3
"""CPU smoke demo for multi-BS waveform propagation and IQ recovery."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signal_channel import (  # noqa: E402
    ChannelPath,
    LinkChannel,
    MultiBaseStationScene,
    TimeVaryingFlatChannel,
    build_training_frames,
    orthogonal_pilots,
    qpsk_waveform,
    separate_and_recover,
)


def main() -> int:
    source_ids = ["bs-001", "bs-002", "bs-003"]
    waveforms = {
        source_id: qpsk_waveform(128, samples_per_symbol=1, sample_rate_hz=1e6, seed=11 + i).as_1d()
        for i, source_id in enumerate(source_ids)
    }
    pilots = orthogonal_pilots(len(source_ids), 16, seed=7)
    frames, layout = build_training_frames(waveforms, pilots, guard_samples=8)

    scene = MultiBaseStationScene()
    gains = [0.85 + 0.10j, -0.35 + 0.42j, 0.18 - 0.55j]
    for receiver_id in ("rx_rooftop", "rx_street"):
        for source_id, gain in zip(source_ids, gains):
            scene.add_link(receiver_id, source_id, TimeVaryingFlatChannel(np.asarray([gain]), 1e6))
    received, contributions = scene.propagate(
        frames,
        noise_std=1e-4,
        return_contributions=True,
    )
    recovered = separate_and_recover(
        received["rx_rooftop"], frames, pilots, layout=layout, max_delay_samples=0
    )
    error = max(
        float(np.max(np.abs(recovered["recovered_payloads"][source_id] - waveforms[source_id])))
        for source_id in source_ids
    )

    # Exercise explicit multipath convolution separately from the flat-fading
    # coded link used for separation.
    multipath = LinkChannel(sample_rate_hz=1e6)
    multipath.paths.append(ChannelPath(gain=0.2 - 0.1j, delay_samples=3))
    echo = multipath.propagate(waveforms[source_ids[0]])

    print({
        "receivers": sorted(received),
        "sources": source_ids,
        "max_recovery_error": error,
        "pilot_fit_relative_residual": recovered["pilot_fit_relative_residual"],
        "rx_samples": {key: int(value.size) for key, value in received.items()},
        "contribution_samples": {key: sorted(value) for key, value in contributions.items()},
        "multipath_samples": int(echo.size),
    })
    if error > 5e-3:
        raise SystemExit(f"recovery error too large: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
