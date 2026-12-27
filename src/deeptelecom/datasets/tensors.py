"""Contracts derived from the three DTUAV-V1 inventory branches, not NPZ key counts."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

ETOILE = "dtuav-etoile-32key-v1"
FLOOR = "dtuav-floor-wall-24key-v1"
SCHEMAS = {
    name: json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf8"))
    for name in (ETOILE, FLOOR)
}
MAX_BYTES = 16 << 20
ArrayDict = dict[str, np.ndarray]


def _pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key {k}")
        obj[k] = v
    return obj


def _reject(token):
    raise ValueError(f"invalid JSON number {token}")


def parse_json(raw: bytes | str) -> Any:
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_reject)


def semantic_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """deeptelecom-array-semantic-sha256-v1, retaining scalar shape [], endianness and strings."""
    digest = hashlib.sha256()
    for k in sorted(arrays):
        x = arrays[k]
        if x.dtype.hasobject:
            raise ValueError("object arrays cannot be hashed")
        for blob in (
            k.encode(),
            x.dtype.str.encode("ascii"),
            json.dumps(x.shape, separators=(",", ":")).encode(),
            x.tobytes(order="C"),
        ):
            digest.update(len(blob).to_bytes(8, "big"))
            digest.update(blob)
    return digest.hexdigest()


def _read(raw: bytes, fields: dict) -> ArrayDict:
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        expected = {key + ".npy" for key in fields}
        if set(names) != expected or len(names) != len(expected):
            raise ValueError(f"wrong or duplicate NPZ keys: {sorted(expected ^ set(names))[:8]}")
        if sum(x.file_size for x in archive.infolist()) > MAX_BYTES:
            raise ValueError("oversized uncompressed NPZ")
        for key in fields:
            buf = io.BytesIO(archive.read(key + ".npy"))
            # Check the declared tensor size before NumPy can allocate memory.
            fmt = np.lib.format
            version = fmt.read_magic(buf)
            if version not in {(1, 0), (2, 0)}:
                raise ValueError(f"{key}: unsupported NPY format {version}")
            header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
            shape, _, dtype = header(buf)
            if (
                dtype.hasobject
                or dtype.kind not in "ifcU"
                or dtype.itemsize == 0
                or len(shape) > 3
                or any(d <= 0 or d > 2048 for d in shape)
                or buf.tell() + math.prod(shape) * dtype.itemsize != buf.getbuffer().nbytes
            ):
                raise ValueError(f"{key}: invalid shape, dtype or byte size")
            buf.seek(0)
            arrays[key] = np.load(buf, allow_pickle=False)
    return arrays


def validate_npz(
    source: str | Path | bytes,
    tensor_schema_id: str,
    *,
    class_id: str | None = None,
    semantic_hash: str | None = None,
) -> ArrayDict:
    """Read and validate one tensor. The caller supplies the sidecar's tensor_schema_id."""
    if tensor_schema_id not in SCHEMAS:
        raise ValueError(f"unknown tensor_schema_id {tensor_schema_id!r}")
    schema = SCHEMAS[tensor_schema_id]
    if isinstance(source, bytes):
        raw = source
    else:
        with Path(source).open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("oversized NPZ")
    try:
        x = _read(raw, schema["arrays"])
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f"invalid NPZ: {exc}") from exc
    meta = parse_json(str(x["metadata_json"].item()))
    if not isinstance(meta, dict) or meta.get("class_id") not in schema["geometry"]:
        raise ValueError("metadata_json: unknown class_id")
    if class_id is not None and meta["class_id"] != class_id:
        raise ValueError("class_id mismatch")
    dims = schema["dimensions"] | schema["geometry"][meta["class_id"]]
    for k, field in schema["arrays"].items():
        arr = x[k]
        expected = tuple(dims[axis] for axis in field["axes"])
        if arr.shape != expected:
            raise ValueError(f"{k}: shape {arr.shape} expected {expected}")
        if field["dtype"] == "unicode":
            if not arr.dtype.str.startswith("<U"):
                raise ValueError(f"{k}: expected little-endian Unicode")
        elif arr.dtype.str != field["dtype"] or not np.isfinite(arr).all():
            raise ValueError(f"{k}: wrong dtype {arr.dtype.str} or non-finite value")
    labels = parse_json(str(x["labels_json"].item()))
    if (
        not isinstance(labels, list)
        or len(labels) != dims["p"]
        or not all(isinstance(s, str) for s in labels)
    ):
        raise ValueError("labels_json: expected a string per scatterer")
    for k, value in {
        "scene_name": schema["scene"],
        "num_snapshots": dims["t"],
        "num_scatterers": dims["p"],
    }.items():
        if meta.get(k) != value:
            raise ValueError(f"metadata_json: {k} must be {value}")
    fs = meta.get("sampling_rate_hz")
    if type(fs) not in (int, float) or not math.isfinite(fs) or fs <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    if not np.array_equal(x["rt_solved_indices"], np.arange(dims["t"])):
        raise ValueError("missing, repeated or out-of-order RT snapshots")
    if (
        np.any(x["path_counts"] < 0)
        or not np.array_equal(x["path_counts"], x["rt_path_counts_solved"])
        or not np.array_equal(x["csi_one_way"], x["rt_csi_one_way_solved"])
    ):
        raise ValueError("solved and stored RT arrays disagree")
    bins = np.fft.fftshift(np.fft.fftfreq(dims["f"], 1 / fs))
    if not np.allclose(x["f_axis"], bins, rtol=1e-6, atol=1e-5):
        raise ValueError("invalid f_axis")
    window, overlap = meta.get("stft_window_size"), meta.get("stft_overlap")
    if (
        type(window) is not int
        or type(overlap) is not int
        or not 0 <= overlap < window <= dims["f"]
    ):
        raise ValueError("invalid STFT parameters")
    times = (np.arange(0, dims["t"] - window + 1, window - overlap) + window / 2) / fs
    if len(times) != dims["w"] or not np.allclose(x["t_axis"], times, rtol=1e-6, atol=1e-9):
        raise ValueError("invalid t_axis")
    if not np.allclose(x["signal_clean"], x["return_per_scatterer"].sum(1), rtol=1e-10, atol=0):
        raise ValueError("monostatic returns do not sum to signal_clean")
    if semantic_hash is not None and semantic_sha256(x) != semantic_hash:
        raise ValueError("semantic_sha256 mismatch")
    return x
