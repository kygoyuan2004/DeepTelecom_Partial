"""Bounded numerical input for the signal channel APIs. No object deserialization."""

from __future__ import annotations

import io
import json
import math
import struct
import zlib
from collections.abc import Mapping
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

MAX_BYTES = 128 * 1024**2
MAX_ITEMS = 8_388_608
MAX_SAMPLES = 4_194_304
MAX_TEXT = 65_536
MAX_WORK = 64_000_000


def count(value, name, lower=1, upper=MAX_ITEMS):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not lower <= int(value) <= upper
    ):
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    return int(value)


def number(value, name, *, positive=False, nonnegative=False):
    a = np.asarray(value)
    if a.size != 1 or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real scalar")
    x = float(a.item())
    if not math.isfinite(x) or (positive and x <= 0) or (nonnegative and x < 0):
        raise ValueError(f"invalid {name}")
    return x


def array(data, name, *, dtype=None, ranks=None, limit=MAX_ITEMS):
    x = np.asarray(data)
    if (
        x.size == 0
        or x.size > limit
        or x.dtype.kind not in "iufc"
        or (ranks and x.ndim not in ranks)
    ):
        raise ValueError(f"invalid {name} shape or dtype: {x.shape}, {x.dtype}")
    if dtype is not None:
        if np.iscomplexobj(x) and np.dtype(dtype).kind != "c":
            raise ValueError(f"{name} must be real")
        with np.errstate(over="ignore", invalid="ignore"):
            x = x.astype(dtype, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite and representable")
    return x


def vector(data, name, *, dtype=None):
    x = array(data, name, dtype=dtype, ranks=(1, 2))
    if x.ndim == 2 and 1 not in x.shape:
        raise ValueError(f"{name} must be a vector")
    return x.reshape(-1)


def text(value, name):
    x = np.asarray(value)
    if x.size != 1 or x.dtype.kind not in "US":
        raise ValueError(f"{name} must be scalar text")
    s = x.item()
    s = s.decode("utf8") if isinstance(s, bytes) else str(s)
    if len(s.encode("utf8")) > MAX_TEXT:
        raise ValueError(f"oversized {name}")
    return s


def identifier(value, name):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 256
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(f"invalid {name}")
    return value


def _scalar(item):
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError("numeric scalars and JSON metadata only")


def metadata_json(value):
    if not isinstance(value, Mapping):
        raise ValueError("metadata must be a mapping")
    raw = json.dumps(
        dict(value), sort_keys=True, ensure_ascii=False, allow_nan=False, default=_scalar
    )
    if len(raw.encode("utf8")) > MAX_TEXT:
        raise ValueError("oversized metadata")
    return raw


def metadata(payload):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate metadata field")
        return result

    if "metadata_json" not in payload:
        return {}
    parsed = json.loads(text(payload["metadata_json"], "metadata_json"), object_pairs_hook=unique)
    metadata_json(parsed)
    return parsed


def scalar(payload, override, keys, name, *, optional=False):
    values = [payload[k] for k in keys if k in payload]
    if override is not None:
        values.append(override)
    if not values:
        if optional:
            return None
        raise ValueError(f"{name} is required")
    numbers = []
    for v in values:
        a = np.asarray(v)
        # The upstream writer used a scalar NaN for an absent carrier only.
        if (
            optional
            and name == "center_frequency_hz"
            and a.size == 1
            and a.dtype.kind == "f"
            and np.isnan(a.item())
            and v is not override
        ):
            continue
        numbers.append(number(a, name, positive=True))
    if not numbers:
        return None
    if any(not math.isclose(f, numbers[0], rel_tol=1e-7) for f in numbers[1:]):
        raise ValueError(f"conflicting {name} values")
    return numbers[0]


def choose(payload, key, aliases, *, required=True):
    if key is not None:
        if key not in payload:
            raise KeyError(f"missing variable {key}")
        return key
    matches = [k for k in aliases if k in payload]
    if len(matches) > 1:
        raise ValueError(f"ambiguous variables {matches}, specify an explicit key")
    if not matches and required:
        raise ValueError(f"missing variable, expected one of {aliases}")
    return matches[0] if matches else None


def file_bytes(path, limit=MAX_BYTES):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    if not 0 < p.stat().st_size <= limit:
        raise ValueError("empty or oversized input")
    with p.open("rb") as stream:
        contents = stream.read(limit + 1)
    if not 0 < len(contents) <= limit:
        raise ValueError("empty or oversized input")
    return contents


def _npy(stream, size):
    version = np.lib.format.read_magic(stream)
    if version not in {(1, 0), (2, 0)}:
        raise ValueError("unsupported NPY version")
    parse = (
        np.lib.format.read_array_header_1_0
        if version == (1, 0)
        else np.lib.format.read_array_header_2_0
    )
    shape, _, dtype = parse(stream)
    elements = math.prod(shape)
    if (
        dtype.hasobject
        or dtype.kind not in "biufcSU"
        or not dtype.itemsize
        or len(shape) > 8
        or any(dim < 0 or dim > MAX_ITEMS for dim in shape)
        or elements > MAX_ITEMS
        or elements * dtype.itemsize + stream.tell() != size
    ):
        raise ValueError("invalid, oversized or object NPY array")


def _npz(raw):
    try:
        with ZipFile(io.BytesIO(raw)) as z:
            members = z.infolist()
            if (
                not 1 <= len(members) <= 96
                or len(set(z.namelist())) != len(members)
                or sum(m.file_size for m in members) > MAX_BYTES
            ):
                raise ValueError("duplicate or oversized NPZ members")
            names = set()
            for m in members:
                if (
                    not m.filename.endswith(".npy")
                    or "/" in m.filename
                    or "\\" in m.filename
                    or m.flag_bits & 1
                ):
                    raise ValueError("NPZ must contain plain NPY members")
                name = m.filename[:-4]
                if not name or name.endswith(".npy"):
                    raise ValueError("ambiguous NPZ member")
                with z.open(m) as stream:
                    _npy(stream, m.file_size)
                names.add(name)
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            return {k: data[k] for k in names}
    except (BadZipFile, EOFError) as exc:
        raise ValueError("invalid NPZ input") from exc


def _mat(raw, keys):
    """Accept MATLAB v5-v7.2 numeric variables. Bound compressed blocks before SciPy."""
    from scipy.io import loadmat, whosmat

    order = {b"IM": "<", b"MI": ">"}.get(raw[126:128])
    if order is None:
        raise ValueError("only MATLAB v5 to v7.2 MAT files are supported")
    pos, budget, n = 128, MAX_BYTES, 0
    while pos < len(raw):
        n += 1
        if n > 128 or pos + 8 > len(raw):
            raise ValueError("invalid MAT directory")
        tag, size = struct.unpack_from(order + "II", raw, pos)
        pos += 8
        if tag not in (14, 15) or not size or pos + size > len(raw):
            raise ValueError("invalid MAT matrix block")
        if tag == 15:
            decoder = zlib.decompressobj()
            try:
                block = decoder.decompress(memoryview(raw)[pos : pos + size], budget + 1)
            except zlib.error as exc:
                raise ValueError("invalid compressed MAT data") from exc
            if not decoder.eof or decoder.unused_data or len(block) > budget:
                raise ValueError("invalid or oversized compressed MAT block")
            budget -= len(block)
            del block
        else:
            budget -= size
        if budget < 0:
            raise ValueError("oversized MAT file")
        pos += size
    info = whosmat(io.BytesIO(raw), appendmat=False)
    if len({k for k, _, _ in info}) != len(info):
        raise ValueError("duplicate MAT variable")
    selected = []
    numeric = {"double", "single", *(s + str(b) for s in ("int", "uint") for b in (8, 16, 32, 64))}
    for key, shape, kind in info:
        if key not in keys:
            continue
        allowed = numeric | ({"char"} if key in ("tx_id", "rx_id", "metadata_json") else set())
        if key == "valid":
            allowed = allowed | {"logical"}
        if (
            kind not in allowed
            or len(shape) > 8
            or math.prod(shape) > MAX_ITEMS
            or max(shape, default=0) > MAX_ITEMS
        ):
            raise ValueError(f"unsupported MAT variable {key}")
        selected.append(key)
    if not selected:
        raise ValueError("no supported MAT variables")
    data = loadmat(
        io.BytesIO(raw),
        variable_names=selected,
        squeeze_me=False,
        verify_compressed_data_integrity=True,
    )
    return {k: data[k] for k in selected}


def fields(path, keys):
    raw = file_bytes(path)
    suffix = Path(path).suffix.lower()
    if suffix == ".npz":
        return _npz(raw)
    if suffix == ".npy":
        _npy(io.BytesIO(raw), len(raw))
        return {"samples": np.load(io.BytesIO(raw), allow_pickle=False)}
    if suffix == ".mat":
        return _mat(raw, set(keys))
    raise ValueError("expected an NPY, NPZ or MAT file")


def write_npz(path, payload):
    p = Path(path)
    if p.suffix.lower() != ".npz":
        raise ValueError("use the .npz suffix")
    arrays = {k: np.asarray(v) for k, v in payload.items()}
    if sum(a.nbytes + 256 for a in arrays.values()) > MAX_BYTES or any(
        a.dtype.hasobject or a.size > MAX_ITEMS for a in arrays.values()
    ):
        raise ValueError("oversized or object NPZ output")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return p
