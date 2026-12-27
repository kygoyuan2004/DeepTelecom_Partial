"""Pinned manifest, per-shard verification and resumable DTUAV-V1 validation."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .tensors import ETOILE, FLOOR, MAX_BYTES, SCHEMAS, ArrayDict, parse_json, validate_npz

REVISION = "de7fc35cb41af3d9c5b2f52dab5483e3ceb623b3"
MANIFEST_HASH = "4abd2c95f974f81175fe6d10b5976567ab5b6abb43621f2a1e37db0b2b271206"
CHECKSUM_HASH = "cce2082932988d8c63972570535171e5ba217e45a9ec829a601aef8ad7086f57"
ALGORITHM = "deeptelecom-array-semantic-sha256-v1"
Row = dict[str, Any]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _inside(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("path outside dataset root")
    return target


def _sidecar(row: Row) -> dict:
    return {
        "sidecar_version": "deeptelecom.sample-sidecar.v1",
        "dataset_id": "KYGOYUAN/DeepTelecom_Partial",
        "dataset_version": "v1.0.0",
        **{
            k: row[k]
            for k in (
                "plan_id",
                "global_sample_id",
                "class_id",
                "tensor_schema_id",
                "semantic_hash_algorithm",
                "semantic_sha256",
                "target_shard",
            )
        },
        "members": {
            ext: row[k + "_member"]
            for ext, k in (("npz", "tensor"), ("png", "image"), ("json", "json"))
        },
        "files": {
            ext: {"bytes": row[k + "_size_bytes"], "sha256": row[k + "_sha256"]}
            for ext, k in (("npz", "tensor"), ("png", "image"))
        },
        "provenance": {
            k: row[k]
            for k in (
                "source_server",
                "source_root_id",
                "source_uid",
                "original_sample_id",
                "original_index",
                "batch_id",
                "source_schema_id",
            )
        },
    }


def _inventory(root: Path) -> tuple[dict, dict, dict]:
    checks = _inside(root, "checksums/v1/SHA256SUMS").read_bytes().replace(b"\r\n", b"\n")
    manifest = _inside(root, "manifests/v1/all_samples.jsonl.gz")
    if _sha(checks) != CHECKSUM_HASH or _file_sha(manifest) != MANIFEST_HASH:
        raise ValueError("DTUAV-V1 manifest or checksum list differs from frozen revision")
    hashes = {
        p: h
        for h, p in (line.split("  ", 1) for line in checks.decode().splitlines())
        if re.fullmatch(r"data/v1/shards/shard-[0-9]{5}\.tar", p)
    }
    by_shard = defaultdict(dict)
    counts, classes, sources = Counter(), Counter(), Counter()
    seen = set()
    with gzip.open(manifest, "rb") as rows:
        for i, line in enumerate(rows, 1):
            row = parse_json(line)
            sid = row["global_sample_id"]
            tid = row["tensor_schema_id"]
            path = row["target_shard"]
            if (
                row["decision"] != "accepted"
                or sid != f"DTUAV-V1-{i:06d}"
                or tid not in SCHEMAS
                or path not in hashes
                or row["semantic_sha256"] in seen
                or row["semantic_hash_algorithm"] != ALGORITHM
                or _sidecar(row)["members"]
                != {ext: f"{sid}.{ext}" for ext in ("npz", "png", "json")}
            ):
                raise ValueError(f"invalid frozen manifest row {i}")
            seen.add(row["semantic_sha256"])
            counts[tid] += 1
            classes[row["class_id"]] += 1
            sources[row["source_schema_id"]] += 1
            by_shard[path][sid] = row
    if counts != {ETOILE: 44948, FLOOR: 40} or set(by_shard) != set(hashes) or len(hashes) != 140:
        raise ValueError("frozen counts differ from registry")
    return (
        by_shard,
        hashes,
        {
            "manifest_sha256": MANIFEST_HASH,
            "checksums_sha256_lf": CHECKSUM_HASH,
            "tensor_schema_counts": dict(counts),
            "class_counts": dict(classes),
            "source_schema_counts": dict(sources),
            "unique_semantic_hashes": len(seen),
        },
    )


def _triples(path: Path, rows: dict[str, Row]) -> Iterator[tuple[str, dict[str, bytes]]]:
    """Frozen WebDataset always writes the three members contiguously. Never extract to disk."""
    remaining = set(rows)
    group = {}
    current = None
    with tarfile.open(path, mode="r|") as archive:
        for member in archive:
            sid, _, ext = member.name.rpartition(".")
            if (
                sid not in remaining
                or not member.isfile()
                or ext not in ("json", "png", "npz")
                or ext in group
                or not 0 < member.size <= MAX_BYTES
                or current not in (None, sid)
            ):
                raise ValueError(
                    f"unknown, duplicate, oversized or ungrouped member {member.name!r}"
                )
            current = sid
            with archive.extractfile(member) as stream:
                group[ext] = stream.read()
            if len(group) == 3:
                remaining.remove(sid)
                yield sid, group
                current, group = None, {}
    if remaining:
        raise ValueError(f"incomplete triples: {sorted(remaining)}")


def _validate(row: Row, raw: dict[str, bytes]) -> tuple[dict, ArrayDict]:
    meta = parse_json(raw["json"])
    if meta != _sidecar(row):
        raise ValueError("sidecar and frozen manifest disagree")
    for ext, record in meta["files"].items():
        if len(raw[ext]) != record["bytes"] or _sha(raw[ext]) != record["sha256"]:
            raise ValueError(f"{ext} size or digest mismatch")
    if not raw["png"].startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("PNG signature mismatch")
    arrays = validate_npz(
        raw["npz"],
        meta["tensor_schema_id"],
        class_id=meta["class_id"],
        semantic_hash=meta["semantic_sha256"],
    )
    return meta, arrays


def iter_samples(root: Path | str, shard: int) -> Iterator[tuple[dict, ArrayDict, bytes]]:
    """Yield sidecar, arrays and PNG bytes from a checksum-verified local shard."""
    root = Path(root)
    by_shard, hashes, _ = _inventory(root)
    key = f"data/v1/shards/shard-{shard:05d}.tar"
    if key not in hashes:
        raise ValueError("invalid shard")
    path = _inside(root, key)
    if _file_sha(path) != hashes[key]:
        raise ValueError(f"{key}: shard SHA256 mismatch")
    for sid, raw in _triples(path, by_shard[key]):
        yield *_validate(by_shard[key][sid], raw), raw["png"]


def _scan(path: Path, rows: dict[str, Row], expected_hash: str, previous: dict) -> dict:
    if not path.is_file():
        return {"state": "BLOCKED", "reason": "missing TAR", "expected": len(rows)}
    errors = {}
    try:
        if _file_sha(path) != expected_hash:
            raise ValueError("shard SHA256 mismatch, rejected before decoding")
        if (
            previous.get("state") == "PASS"
            and previous.get("sha256") == expected_hash
            and previous.get("expected") == len(rows)
        ):
            return previous | {"resumed": True}
        for sid, raw in _triples(path, rows):
            try:
                _validate(rows[sid], raw)
            except (ValueError, OSError, TypeError, KeyError, OverflowError) as exc:
                errors[sid] = str(exc)
    except (ValueError, OSError, tarfile.TarError) as exc:
        return {"state": "FAIL", "expected": len(rows), "reason": str(exc), "errors": errors}
    return {
        "state": "FAIL" if errors else "PASS",
        "expected": len(rows),
        "sha256": expected_hash,
        "errors": errors,
    }


def _checkpoint(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        json.dump(report, out, indent=2, sort_keys=True)
        out.write("\n")
    tmp.replace(path)


def verify_release(root: Path | str, report_path: Path | str, *, resume: bool = False) -> dict:
    """Validate all 140 local TARs. The checkpoint is a trusted, local progress file."""
    root = Path(root)
    output = Path(report_path)
    previous = {}
    if output.exists():
        if not resume:
            raise FileExistsError("report already exists, use another path or --resume")
        previous = parse_json(output.read_bytes())
        if previous.get("revision") != REVISION:
            raise ValueError("not a DTUAV-V1 checkpoint")
    inventory, hashes, metadata = _inventory(root)
    fingerprint = _sha(
        b"".join(
            Path(__file__).with_name(name).read_bytes()
            for name in ("release.py", "tensors.py", ETOILE + ".json", FLOOR + ".json")
        )
    )
    cache = previous["shards"] if previous.get("validator_sha256") == fingerprint else {}
    report = {
        "revision": REVISION,
        "validator_sha256": fingerprint,
        "inventory": metadata,
        "shards": {},
        "state": "IN_PROGRESS",
    }
    summary = {
        k: {"expected": v, "passed": 0, "failed": 0, "skipped": 0}
        for k, v in metadata["tensor_schema_counts"].items()
    }
    for key, rows in sorted(inventory.items()):
        try:
            item = _scan(_inside(root, key), rows, hashes[key], cache.get(key, {}))
        except ValueError as exc:
            item = {"state": "FAIL", "expected": len(rows), "reason": str(exc)}
        report["shards"][key] = item
        for sid, row in rows.items():
            if item["state"] == "BLOCKED":
                result = "skipped"
            elif "reason" in item or sid in item["errors"]:
                result = "failed"
            else:
                result = "passed"
            summary[row["tensor_schema_id"]][result] += 1
        _checkpoint(output, report)
    report["by_tensor_schema"] = summary
    report["counts"] = {
        k: sum(item[k] for item in summary.values())
        for k in ("expected", "passed", "failed", "skipped")
    }
    for c in [report["counts"], *summary.values()]:
        c["checked"] = c["passed"] + c["failed"]
    states = Counter(item["state"] for item in report["shards"].values())
    report["shard_counts"] = dict(states)
    report["state"] = "FAIL" if states["FAIL"] else "BLOCKED" if states["BLOCKED"] else "PASS"
    _checkpoint(output, report)
    return report
