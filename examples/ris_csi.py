"""Round-trip a binary CSI calibration on a synthetic passive surface (base wheel only)."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import deeptelecom as dt
from deeptelecom.bundle import write


def run(out):
    if out.exists():
        raise FileExistsError(out)
    rng = np.random.default_rng(745)
    c = dt.preset("ris")
    c.ris.rows = c.ris.columns = 4
    c.ris.bits = 1
    c.ris.amplitude_scale = rng.uniform(0.7, 1.0, (4, 4)).tolist()
    c.ris.phase_error_rad = rng.uniform(-0.8, 0.8, (4, 4)).tolist()
    dt.validate(c)
    field = dt.RISBackend()

    def probe(bits):
        cfg = c.model_copy(deep=True)
        cfg.ris.mode = "fixed"
        cfg.ris.phase_rad = (np.pi * bits).tolist()
        return field.solve(cfg)["cfr"]

    labels = rng.choice(2**16, 64, replace=False)
    states = ((labels[:, None] >> np.arange(16)) & 1).reshape(-1, 4, 4)
    h = np.stack([probe(x) for x in states])
    tones = np.arange(-4, 5)
    link = "synthetic-binary-geometry"
    train = dt.CSISweep(link, c.radio.frequency_hz, tones, states[:48], h[:48])
    test = dt.CSISweep(link, c.radio.frequency_hz, tones, states[48:], h[48:])
    book = dt.CSISweep(**test.axes())
    model = dt.fit_csi(train)
    score = model.evaluate(test)
    pred = model.predict(book)
    np.testing.assert_allclose(pred, test.csi, rtol=1e-10, atol=1e-15)
    idx = int(np.mean(abs(pred) ** 2, axis=1).argmax())
    if idx != np.mean(abs(test.csi) ** 2, axis=1).argmax():
        raise ValueError("candidate selection mismatch")

    # The empirical model has no geometry. Check its best single-tone command in the solver.
    selected = model.optimize(0)
    actual = probe(selected)[4]
    reference = field.solve(dt.optimize_ris(c))["cfr"][4]
    np.testing.assert_allclose(abs(actual), abs(reference), rtol=1e-10, atol=1e-15)
    summary = dict(
        scope="Synthetic noiseless consistency only. One 4x4 binary panel, 3.5 GHz, nine tones.",
        training_commands=len(train.states),
        evaluation=score,
        selected_index=idx,
        predicted_optimum_replayed_amplitude=float(abs(actual)),
        geometric_optimum_amplitude=float(abs(reference)),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "example"
        folder.mkdir()
        train.save(folder / "train.npz")
        test.save(folder / "holdout.npz")
        book.save(folder / "candidates.npz")
        np.savetxt(folder / "tone0.csv", selected, fmt="%d", delimiter=",")
        write(folder / "report.json", summary)
        write(folder / "geometry.json", c.model_dump())
        if out.exists():
            raise FileExistsError(out)
        folder.rename(out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(run(parser.parse_args().out))
