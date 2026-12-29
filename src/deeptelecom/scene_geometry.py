"""Dependency-light geometry conversion for Sionna scene workers.

The scene importer records external geometry without silently changing it.  This
module is the explicit conversion step.  It supports the common triangle subset
of GLB/glTF and a useful OSM XML subset containing building and highway ways.
The output is an OBJ mesh directory plus a Mitsuba/Sionna XML scene.  PBF and
advanced glTF extensions remain delegated to an optional worker.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


class SceneGeometryError(ValueError):
    """Raised when an external geometry file cannot be converted safely."""


@dataclass
class Mesh:
    vertices: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]

    def extend(self, other: "Mesh") -> None:
        offset = len(self.vertices)
        self.vertices.extend(other.vertices)
        self.faces.extend((a + offset, b + offset, c + offset) for a, b, c in other.faces)


def _glb_chunks(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"glTF":
        raise SceneGeometryError(f"invalid GLB header: {path}")
    version, declared = struct.unpack_from("<II", data, 4)
    if version != 2 or declared > len(data):
        raise SceneGeometryError(f"unsupported GLB version or length: {path}")
    cursor = 12
    document: dict[str, Any] | None = None
    binary = b""
    while cursor + 8 <= min(declared, len(data)):
        length, chunk_type = struct.unpack_from("<II", data, cursor)
        cursor += 8
        chunk = data[cursor : cursor + length]
        cursor += length
        if chunk_type == 0x4E4F534A:  # JSON
            try:
                document = json.loads(chunk.rstrip(b" \\0").decode("utf8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SceneGeometryError(f"invalid GLB JSON: {path}") from exc
        elif chunk_type == 0x004E4942:  # BIN
            binary = bytes(chunk)
    if not isinstance(document, dict):
        raise SceneGeometryError(f"GLB has no JSON chunk: {path}")
    return document, binary


def _load_gltf(path: Path) -> tuple[dict[str, Any], bytes]:
    if path.suffix.lower() == ".glb":
        return _glb_chunks(path)
    try:
        document = json.loads(path.read_text(encoding="utf8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SceneGeometryError(f"invalid glTF JSON: {path}") from exc
    buffers = document.get("buffers", [])
    binary = b""
    if buffers:
        uri = buffers[0].get("uri")
        if uri:
            if uri.startswith("data:") and "," in uri:
                binary = base64.b64decode(uri.split(",", 1)[1])
            else:
                binary = (path.parent / uri).read_bytes()
    return document, binary


_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_COMPONENT_FORMAT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}


def _accessor_values(document: dict[str, Any], binary: bytes, index: int) -> list[tuple[float, ...]]:
    accessors = document.get("accessors", [])
    views = document.get("bufferViews", [])
    if index < 0 or index >= len(accessors):
        raise SceneGeometryError(f"missing glTF accessor {index}")
    accessor = accessors[index]
    if "sparse" in accessor:
        raise SceneGeometryError("sparse glTF accessors are not supported by the deterministic worker")
    view_index = accessor.get("bufferView")
    if view_index is None:
        return [(0.0,) * _COMPONENTS.get(accessor.get("type"), 1) for _ in range(accessor["count"])]
    view = views[view_index]
    fmt, size = _COMPONENT_FORMAT.get(accessor.get("componentType"), (None, None))
    components = _COMPONENTS.get(accessor.get("type"))
    if fmt is None or components is None:
        raise SceneGeometryError(f"unsupported glTF accessor {index}")
    component_bytes = size * components
    stride = int(view.get("byteStride", component_bytes))
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    values: list[tuple[float, ...]] = []
    for row in range(int(accessor["count"])):
        offset = start + row * stride
        end = offset + component_bytes
        if end > len(binary):
            raise SceneGeometryError(f"glTF accessor {index} exceeds binary buffer")
        values.append(tuple(struct.unpack_from("<" + fmt * components, binary, offset)))
    return values


def _transform_vertex(vertex: tuple[float, float, float], node: dict[str, Any] | None) -> tuple[float, float, float]:
    if not node:
        return vertex
    if node.get("matrix"):
        m = node["matrix"]
        if len(m) != 16:
            raise SceneGeometryError("glTF node matrix must have 16 values")
        x, y, z = vertex
        # glTF matrices are column-major.
        return (
            m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14],
        )
    x, y, z = vertex
    scale = node.get("scale", [1.0, 1.0, 1.0])
    x, y, z = x * scale[0], y * scale[1], z * scale[2]
    rotation = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    qx, qy, qz, qw = rotation
    # Quaternion rotation, written out to keep the converter dependency-free.
    ix = qw * x + qy * z - qz * y
    iy = qw * y + qz * x - qx * z
    iz = qw * z + qx * y - qy * x
    iw = -qx * x - qy * y - qz * z
    x = ix * qw + iw * -qx + iy * -qz - iz * -qy
    y = iy * qw + iw * -qy + iz * -qx - ix * -qz
    z = iz * qw + iw * -qz + ix * -qy - iy * -qx
    translation = node.get("translation", [0.0, 0.0, 0.0])
    return x + translation[0], y + translation[1], z + translation[2]


def _primitive_mesh(document: dict[str, Any], binary: bytes, primitive: dict[str, Any], node: dict[str, Any] | None) -> Mesh:
    attributes = primitive.get("attributes", {})
    position_accessor = attributes.get("POSITION")
    if position_accessor is None:
        return Mesh([], [])
    positions = [tuple(float(v) for v in row[:3]) for row in _accessor_values(document, binary, position_accessor)]
    positions = [_transform_vertex(value, node) for value in positions]
    if "indices" in primitive:
        indices = [int(row[0]) for row in _accessor_values(document, binary, primitive["indices"])]
    else:
        indices = list(range(len(positions)))
    mode = int(primitive.get("mode", 4))
    faces: list[tuple[int, int, int]] = []
    if mode == 4:
        faces = [(indices[i], indices[i + 1], indices[i + 2]) for i in range(0, len(indices) - 2, 3)]
    elif mode == 5:
        faces = [
            (indices[i], indices[i + 1], indices[i + 2]) if i % 2 == 0 else (indices[i + 1], indices[i], indices[i + 2])
            for i in range(len(indices) - 2)
        ]
    elif mode == 6 and indices:
        faces = [(indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)]
    else:
        raise SceneGeometryError(f"unsupported glTF primitive mode {mode}")
    faces = [face for face in faces if max(face) < len(positions)]
    return Mesh(positions, faces)


def gltf_to_mesh(path: str | Path) -> Mesh:
    """Read triangle primitives from GLB/glTF into a single OBJ-ready mesh."""

    source = Path(path).expanduser().resolve()
    document, binary = _load_gltf(source)
    meshes = document.get("meshes", [])
    nodes = document.get("nodes", [])
    result = Mesh([], [])
    referenced = False
    for node in nodes:
        mesh_index = node.get("mesh")
        if mesh_index is None or mesh_index >= len(meshes):
            continue
        referenced = True
        for primitive in meshes[mesh_index].get("primitives", []):
            result.extend(_primitive_mesh(document, binary, primitive, node))
    if not referenced:
        for mesh in meshes:
            for primitive in mesh.get("primitives", []):
                result.extend(_primitive_mesh(document, binary, primitive, None))
    if not result.vertices or not result.faces:
        raise SceneGeometryError(f"GLB/glTF has no triangle POSITION mesh: {source}")
    return result


def _parse_height(tags: dict[str, str], default_height: float) -> float:
    raw = tags.get("height")
    if raw:
        match = __import__("re").search(r"\d+(?:\.\d+)?", raw)
        if match:
            return max(2.0, float(match.group(0)))
    levels = tags.get("building:levels")
    if levels:
        match = __import__("re").search(r"\d+(?:\.\d+)?", levels)
        if match:
            return max(2.0, float(match.group(0)) * 3.0)
    return default_height


def _local_osm_coordinates(path: Path) -> tuple[dict[str, tuple[float, float]], list[dict[str, Any]]]:
    nodes: dict[str, tuple[float, float]] = {}
    ways: list[dict[str, Any]] = []
    try:
        # A way's nd/tag children must remain available when the way is read.
        # ET.parse keeps this explicit conversion worker deterministic and avoids
        # the common iterparse mistake of clearing children too early.
        root = ET.parse(path).getroot()
        for element in root:
            if element.tag == "node" and element.get("id"):
                lat = element.get("lat")
                lon = element.get("lon")
                if lat is not None and lon is not None:
                    nodes[element.get("id")] = (float(lat), float(lon))
            elif element.tag == "way" and element.get("id"):
                refs = [child.get("ref") for child in element if child.tag == "nd" and child.get("ref")]
                tags = {child.get("k"): child.get("v", "") for child in element if child.tag == "tag" and child.get("k")}
                ways.append({"id": element.get("id"), "refs": refs, "tags": tags})
    except (OSError, ET.ParseError, ValueError) as exc:
        raise SceneGeometryError(f"invalid OSM XML: {path}") from exc
    return nodes, ways


def _osm_mesh(path: Path, default_height: float) -> tuple[Mesh, Mesh, dict[str, Any]]:
    nodes, ways = _local_osm_coordinates(path)
    if not nodes:
        raise SceneGeometryError(f"OSM file has no coordinate nodes: {path}")
    lat0 = sum(value[0] for value in nodes.values()) / len(nodes)
    lon0 = sum(value[1] for value in nodes.values()) / len(nodes)
    cos_lat = math.cos(math.radians(lat0))
    local: dict[str, tuple[float, float]] = {
        key: ((lon - lon0) * 111_320.0 * cos_lat, (lat - lat0) * 110_540.0)
        for key, (lat, lon) in nodes.items()
    }
    buildings = Mesh([], [])
    roads = Mesh([], [])
    building_count = 0
    road_count = 0
    for way in ways:
        points = [local[ref] for ref in way["refs"] if ref in local]
        tags = way["tags"]
        if len(points) < 2:
            continue
        if "building" in tags and len(points) >= 3:
            if points[0] != points[-1]:
                points.append(points[0])
            base = len(buildings.vertices)
            height = _parse_height(tags, default_height)
            for x, y in points[:-1]:
                buildings.vertices.extend(((x, y, 0.0), (x, y, height)))
            count = len(points) - 1
            for i in range(count):
                j = (i + 1) % count
                b0, t0 = base + 2 * i, base + 2 * i + 1
                b1, t1 = base + 2 * j, base + 2 * j + 1
                buildings.faces.extend(((b0, b1, t1), (b0, t1, t0)))
            for i in range(1, count - 1):
                buildings.faces.append((base + 1, base + 2 * i + 1, base + 2 * (i + 1) + 1))
            building_count += 1
        elif "highway" in tags:
            width = 6.0
            highway = tags.get("highway", "")
            if highway in {"footway", "path", "cycleway"}:
                width = 2.0
            elif highway in {"motorway", "trunk"}:
                width = 12.0
            half = width / 2.0
            for (x0, y0), (x1, y1) in zip(points, points[1:]):
                dx, dy = x1 - x0, y1 - y0
                length = math.hypot(dx, dy)
                if length == 0:
                    continue
                nx, ny = -dy / length * half, dx / length * half
                base = len(roads.vertices)
                roads.vertices.extend(((x0 + nx, y0 + ny, 0.0), (x0 - nx, y0 - ny, 0.0), (x1 - nx, y1 - ny, 0.0), (x1 + nx, y1 + ny, 0.0)))
                roads.faces.append((base, base + 1, base + 2))
                roads.faces.append((base, base + 2, base + 3))
                road_count += 1
    if not buildings.faces and not roads.faces:
        raise SceneGeometryError(f"OSM file has no supported building or highway geometry: {path}")
    return buildings, roads, {"node_count": len(nodes), "way_count": len(ways), "building_count": building_count, "road_segment_count": road_count}


def _write_obj(path: Path, mesh: Mesh) -> None:
    if not mesh.faces:
        return
    with path.open("w", encoding="utf8") as stream:
        stream.write("# DeepTelecom deterministic scene geometry\n")
        for x, y, z in mesh.vertices:
            stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for a, b, c in mesh.faces:
            stream.write(f"f {a + 1} {b + 1} {c + 1}\n")


def _sionna_xml(meshes: Iterable[tuple[str, str]], out: Path, frequency_hz: float | None) -> None:
    root = ET.Element("scene", {"version": "2.1.0"})
    concrete = ET.SubElement(root, "bsdf", {"type": "itu-radio-material", "id": "deeptelecom_concrete"})
    for name, value in (
        ("relative_permittivity_a", "5.31"),
        ("relative_permittivity_b", "0.0"),
        ("conductivity_a", "0.0326"),
        ("conductivity_b", "0.8095"),
        ("thickness", "0.15"),
        ("scattering_coefficient", "0.3"),
    ):
        ET.SubElement(concrete, "float", {"name": name, "value": value})
    for index, (filename, material) in enumerate(meshes):
        shape = ET.SubElement(root, "shape", {"type": "obj", "id": f"mesh-{index}"})
        ET.SubElement(shape, "string", {"name": "filename", "value": filename})
        ET.SubElement(shape, "ref", {"name": "bsdf", "id": "deeptelecom_concrete"})
    xml = '<?xml version="1.0" encoding="utf-8" ?>\n' + ET.tostring(root, encoding="unicode")
    (out / "scene.xml").write_text(xml, encoding="utf8")
    if frequency_hz is not None:
        (out / "frequency_hz.txt").write_text(f"{float(frequency_hz):.9g}\n", encoding="utf8")


def convert_scene_geometry(
    source: str | Path,
    out: str | Path,
    *,
    frequency_hz: float | None = None,
    default_building_height_m: float = 9.0,
) -> dict[str, Any]:
    """Convert GLB/glTF or OSM XML geometry into a Sionna XML package."""

    source_path = Path(source).expanduser().resolve()
    out_path = Path(out).expanduser().resolve()
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    mesh_dir = out_path / "meshes"
    mesh_dir.mkdir()
    suffix = source_path.suffix.lower()
    outputs: list[tuple[str, str]] = []
    summary: dict[str, Any] = {"source": str(source_path), "source_format": suffix.lstrip("."), "schema_id": "deeptelecom-scene-geometry-v1"}
    if suffix in {".glb", ".gltf"}:
        mesh = gltf_to_mesh(source_path)
        _write_obj(mesh_dir / "scene.obj", mesh)
        outputs.append(("meshes/scene.obj", "concrete"))
        summary.update({"vertex_count": len(mesh.vertices), "face_count": len(mesh.faces)})
    elif suffix == ".osm":
        buildings, roads, osm_summary = _osm_mesh(source_path, default_building_height_m)
        if buildings.faces:
            _write_obj(mesh_dir / "buildings.obj", buildings)
            outputs.append(("meshes/buildings.obj", "concrete"))
        if roads.faces:
            _write_obj(mesh_dir / "roads.obj", roads)
            outputs.append(("meshes/roads.obj", "concrete"))
        summary.update(osm_summary)
    elif suffix in {".obj", ".ply"}:
        target = mesh_dir / source_path.name
        target.write_bytes(source_path.read_bytes())
        outputs.append((f"meshes/{target.name}", "concrete"))
        summary["copied_geometry"] = target.name
    else:
        raise SceneGeometryError(f"conversion is unavailable for {suffix or 'unknown'}")
    _sionna_xml(outputs, out_path, frequency_hz)
    summary["outputs"] = [item[0] for item in outputs]
    summary["status"] = "succeeded"
    (out_path / "geometry_conversion.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    return summary

