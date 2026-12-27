"""A training-free participant. Requires only NumPy and the held-out test.npz file."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def submit(inputs, destination):
    with np.load(inputs, allow_pickle=False) as file:
        if sorted(file.files) != ["observed", "row_id"]:
            raise ValueError("need a label-free test export")
        x, ids = file["observed"], file["row_id"]
    if x.ndim != 2 or x.shape[1] < 2 or len(ids) != len(x) or x.dtype.kind != "c":
        raise ValueError("invalid observed histories")
    # One Doppler rotation per input history. No adjacent rows or fitted parameters.
    correlation = np.array([np.vdot(row[:-1], row[1:]) for row in x])
    rotation = np.divide(
        correlation, abs(correlation), where=correlation != 0, out=np.ones_like(correlation)
    )
    prediction = np.column_stack([x[:, -1] * rotation**h for h in (1, 5)])
    with Path(destination).open("xb") as stream:
        np.savez(stream, row_id=ids, prediction=prediction)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    submit(args.inputs, args.destination)
