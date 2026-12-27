"""Run with python -m examples.ris_mimo. Compare two beams on the same two links."""

from pathlib import Path

import numpy as np

import deeptelecom as dt

ROOT = Path(__file__).resolve().parents[1]


def main():
    c = dt.load_config(ROOT / "configs" / "ris_mimo.yaml")
    links = [(0, 0, 0, 0), (1, 2, 1, 1)]
    carrier = c.radio.offsets_hz.index(0)
    print("Single active TX port per link, centre frequency, received dBm")
    print(f"{'shared panel':22} {'west[0] -> near[0]':>19} {'south[1] -> far[2]':>19}")
    for mode, ref in zip(["off", "focus", "focus"], [links[0], *links], strict=True):
        rx, v, tx, u = ref
        p = c.ris
        p.mode = mode
        p.target_rx, p.target_rx_port = c.receivers[rx].name, v
        p.target_tx, p.target_tx_port = c.transmitters[tx].name, u
        label = "off" if mode == "off" else f"{p.target_tx}[{u}] -> {p.target_rx}[{v}]"
        d = dt.generate(c).data
        np.testing.assert_array_equal(ref, d["reference"])
        powers = [d["mimo_power_dbm"][idx + (carrier,)] for idx in links]
        print(f"{label:22} {powers[0]:19.4f} {powers[1]:19.4f}")


if __name__ == "__main__":
    main()
