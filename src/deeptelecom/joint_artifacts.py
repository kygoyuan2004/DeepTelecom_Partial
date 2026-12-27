"""Small helpers for self-contained, replayable array artifacts."""

import io
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np

from .scenes import canonical


def atomic(path, writer):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as stream:
            writer(stream)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def emit_json(path, record):
    atomic(path, lambda stream: stream.write(canonical(record) + b"\n"))


def arrays(path, values):
    for name, a in values.items():
        valid = np.isfinite(a)
        if name == "path_loss_db":
            valid |= np.isposinf(a)
        if name in {
            "coherent_power_dbm",
            "band_gain_db",
            "path_gain_db",
            "power_dbm",
            "received_power_dbm",
            "serving_power_dbm",
            "off_power_dbm",
            "on_power_dbm",
            "sinr_db",
        }:
            valid |= np.isneginf(a)
        if a.dtype.kind not in "bifuc" or not valid.all():
            raise ValueError(f"invalid array {name}")
    atomic(path, lambda stream: np.savez_compressed(stream, **values))


def compare_arrays(path, expected, *, rtol=2e-10, atol=1e-15):
    """Bound the zip before decoding. Read only a single member at a time."""
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(expected) or set(names) != {k + ".npy" for k in expected}:
                raise ValueError("unexpected or duplicate NPZ members")
            for key in sorted(expected, key=lambda k: k == "stft_db"):
                b = expected[key]
                if key == "stft_db" and "stft" in expected:
                    # The complex spectrum was independently checked above. Validate
                    # its logarithmic rendering against those actual stored bins.
                    z = expected["stft"]
                    b = 20 * np.log10(np.maximum(abs(z), np.finfo(float).tiny))
                    b -= b.max(axis=(-2, -1), keepdims=True)
                name = key + ".npy"
                if archive.getinfo(name).file_size > b.nbytes + 16384:
                    raise ValueError(f"oversized array {key}")
                stream = io.BytesIO(archive.read(name))
                a = np.load(stream, allow_pickle=False)
                if stream.read(1) or a.dtype != b.dtype or a.shape != b.shape:
                    raise ValueError(f"unexpected dtype, shape or trailing content for {key}")
                if a.dtype.kind in "iub":
                    agrees = np.array_equal(a, b)
                else:
                    limit = atol
                    if key == "stft":
                        peak = np.max(abs(b), axis=(-2, -1), keepdims=True)
                        limit = np.minimum(atol, 1024 * np.finfo(float).eps * peak)
                    agrees = np.allclose(a, b, rtol=rtol, atol=limit)
                if not agrees:
                    raise ValueError(f"inconsistent array {key}")
                # Return the actual saved values, not freshly computed ones.
                expected[key] = a
    except (BadZipFile, EOFError, OverflowError, TypeError) as exc:
        raise ValueError("invalid array file") from exc
    return expected


def safe_dir(path, names, *, complete=False):
    path = Path(path)
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)() or not path.is_dir():
        raise ValueError("expected a regular run directory")
    found = {child.name for child in path.iterdir()}
    if not found <= set(names) or (complete and found != set(names)):
        raise ValueError("unexpected or missing artifacts")
    for item in path.rglob("*"):
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise ValueError("linked run member")
