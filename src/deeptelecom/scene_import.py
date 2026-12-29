"""Auditable import of external XML/GLB/OBJ/PLY/OSM scene packages.

The importer deliberately stays dependency-light.  It validates the package
boundary, records hashes and metadata, and produces a stable manifest that can
be handed to a Sionna RT worker.  Geometry conversion remains the
responsibility of the selected worker, so importing a package never silently
turns a missing mesh into an analytical channel.
"""

from __future__ import annotations

import hashlib
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


SCHEMA_ID = "deeptelecom-scene-import-v1"
GEOMETRY_SUFFIXES = {".xml", ".glb", ".gltf", ".obj", ".ply", ".osm", ".pbf"}
METADATA_NAMES = {"metadata.json", "scene_state.json", "scene.json"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _files(source: Path) -> tuple[list[Path], list[Path]]:
    if source.is_file():
        candidates = [source]
    elif source.is_dir():
        candidates = sorted(path for path in source.rglob("*") if path.is_file())
    else:
        raise FileNotFoundError(source)
    geometry = [path for path in candidates if path.suffix.lower() in GEOMETRY_SUFFIXES]
    metadata = [path for path in candidates if path.name.lower() in METADATA_NAMES]
    if not geometry:
        raise ValueError(
            f"scene package has no supported geometry ({', '.join(sorted(GEOMETRY_SUFFIXES))})"
        )
    return geometry, metadata


def _metadata(metadata_files: list[Path]) -> dict[str, Any]:
    for path in metadata_files:
        value = _json(path)
        if value is not None:
            return value
    return {}


def _geometry_summary(path: Path) -> dict[str, Any]:
    """Extract cheap format-level facts without requiring a mesh dependency."""

    suffix = path.suffix.lower()
    summary: dict[str, Any] = {}
    if suffix == ".glb":
        with path.open("rb") as stream:
            header = stream.read(12)
        if len(header) < 12 or header[:4] != b"glTF":
            raise ValueError(f"invalid GLB header: {path}")
        summary.update(
            {
                "magic": "glTF",
                "version": struct.unpack_from("<I", header, 4)[0],
                "declared_length_bytes": struct.unpack_from("<I", header, 8)[0],
            }
        )
    elif suffix == ".gltf":
        document = _json(path)
        if document is None:
            raise ValueError(f"invalid glTF JSON: {path}")
        summary.update(
            {
                "mesh_count": len(document.get("meshes", [])),
                "node_count": len(document.get("nodes", [])),
                "scene_count": len(document.get("scenes", [])),
            }
        )
    elif suffix == ".osm":
        nodes = 0
        ways = 0
        lats: list[float] = []
        lons: list[float] = []
        try:
            for event, element in ET.iterparse(path, events=("end",)):
                if element.tag == "node":
                    nodes += 1
                    if element.get("lat") is not None and element.get("lon") is not None:
                        lats.append(float(element.get("lat")))
                        lons.append(float(element.get("lon")))
                elif element.tag == "way":
                    ways += 1
                element.clear()
        except (OSError, ET.ParseError, ValueError) as exc:
            raise ValueError(f"invalid OSM XML: {path}") from exc
        summary.update({"node_count": nodes, "way_count": ways})
        if lats and lons:
            summary["bbox_wgs84"] = {
                "min_lat": min(lats),
                "min_lon": min(lons),
                "max_lat": max(lats),
                "max_lon": max(lons),
            }
    elif suffix == ".obj":
        vertices = 0
        faces = 0
        with path.open("r", encoding="utf8", errors="ignore") as stream:
            for line in stream:
                if line.startswith("v "):
                    vertices += 1
                elif line.startswith("f "):
                    faces += 1
        summary.update({"vertex_count": vertices, "face_count": faces})
    elif suffix == ".ply":
        with path.open("rb") as stream:
            header = stream.read(8192).decode("ascii", errors="ignore")
        for line in header.splitlines():
            if line.startswith("element vertex "):
                summary["vertex_count"] = int(line.split()[-1])
            elif line.startswith("element face "):
                summary["face_count"] = int(line.split()[-1])
    elif suffix == ".pbf":
        summary["parser"] = "deferred-osmium-or-osmnx-worker"
    return summary


def import_scene_package(
    source: str | Path,
    out: str | Path,
    *,
    source_system: str = "external",
    coordinate_system: str = "x-east-y-north-z-up",
    frequency_hz: float | None = None,
) -> dict[str, Any]:
    """Create a hashed scene-import manifest from a directory or geometry file."""

    source_path = Path(source).expanduser().resolve()
    out_path = Path(out).expanduser().resolve()
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(f"scene import output is not empty: {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)
    geometry, metadata_files = _files(source_path)
    metadata = _metadata(metadata_files)
    scene_meta = metadata.get("scene") if isinstance(metadata.get("scene"), dict) else metadata
    bounds = scene_meta.get("bounds") if isinstance(scene_meta, dict) else None
    if not isinstance(bounds, dict):
        bounds = None
    inferred_frequency = scene_meta.get("frequency_hz") if isinstance(scene_meta, dict) else None
    if frequency_hz is None and isinstance(inferred_frequency, (int, float)):
        frequency_hz = float(inferred_frequency)
    record = {
        "schema_id": SCHEMA_ID,
        "source_system": str(source_system),
        "source_root": str(source_path),
        "coordinate_system": str(coordinate_system),
        "frequency_hz": frequency_hz,
        "geometry": [
            {
                "path": str(path),
                "format": path.suffix.lower().lstrip("."),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "summary": _geometry_summary(path),
            }
            for path in geometry
        ],
        "metadata": [
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in metadata_files
        ],
        "bounds": bounds,
        "scene_name": metadata.get("name") or scene_meta.get("name") or source_path.name,
        "rooms": metadata.get("rooms") if isinstance(metadata.get("rooms"), list) else [],
        "furniture": metadata.get("furniture")
        if isinstance(metadata.get("furniture"), list)
        else [],
        "verification": {
            "geometry_files_present": True,
            "metadata_files_present": bool(metadata_files),
            "worker_execution": "pending",
        },
    }
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    record["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    manifest_path = out_path / "scene_import.json"
    manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return record


def verify_scene_import(manifest: str | Path) -> dict[str, Any]:
    """Re-hash every source file and return a verification receipt."""

    path = Path(manifest).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf8"))
    if data.get("schema_id") != SCHEMA_ID:
        raise ValueError("unexpected scene import schema")
    checked = 0
    mismatches: list[str] = []
    for group in ("geometry", "metadata"):
        for item in data.get(group, []):
            source = Path(item["path"])
            checked += 1
            if not source.is_file():
                mismatches.append(f"missing:{source}")
            elif _sha256(source) != item.get("sha256"):
                mismatches.append(f"hash:{source}")
    return {
        "schema_id": SCHEMA_ID,
        "manifest": str(path),
        "checked_files": checked,
        "passed": not mismatches,
        "mismatches": mismatches,
    }
