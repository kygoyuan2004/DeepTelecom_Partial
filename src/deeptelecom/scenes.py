"""Versioned triangular geometry and a constrained Bridge XML/PLY adapter."""

import hashlib
import json
import re
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path
from xml.etree import ElementTree as ET

from .config import CITIES, ROOMS, MaterialSpec


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def geom(sid):
    # (corner, two edges). Winding points into the room.
    floor = ((-2, -5, 0), (14, 0, 0), (0, 10, 0))
    if sid == "reflector":
        return [floor]
    if sid == "outdoor":
        return []
    planes = [
        floor,
        ((-2, -5, 4), (0, 10, 0), (14, 0, 0)),
        ((-2, -5, 0), (0, 10, 0), (0, 0, 4)),
        ((12, -5, 0), (0, 0, 4), (0, 10, 0)),
        ((-2, -5, 0), (0, 0, 4), (14, 0, 0)),
        ((-2, 5, 0), (14, 0, 0), (0, 0, 4)),
    ]
    if sid == "blocked":
        planes.append(((5, -5, 0), (0, 10, 0), (0, 0, 4)))
    return planes


def _write_mesh(planes, path):
    verts = []
    faces = []
    for o, u, v in planes:
        k = len(verts)
        for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]:
            verts.append(" ".join(str(x + a * y + b * z) for x, y, z in zip(o, u, v, strict=False)))
        faces.extend([f"3 {k} {k + 1} {k + 2}", f"3 {k} {k + 2} {k + 3}"])
    path.write_text(
        f"""ply
format ascii 1.0
element vertex {len(verts)}
property float x
property float y
property float z
element face {len(faces)}
property list uchar int vertex_indices
end_header
"""
        + "\n".join(verts + faces)
        + "\n",
        encoding="ascii",
    )


def write_room(s, folder):
    from .layout import triangles

    groups = triangles(s)
    if not groups:
        raise ValueError("empty outdoor scene uses the free-space backend")
    xml = Path(folder, "scene.xml")
    root = ET.Element("scene", version="3.0.0")
    for k, (planes, m) in enumerate(groups):
        name = "room" if not k else f"partition-{k}"
        mid = f"material-{k}"
        path = Path(folder, name + ".ply")
        _write_mesh(planes, path)
        mat = ET.SubElement(root, "bsdf", type="radio-material", id=mid)
        for key, value in [
            ("relative_permittivity", m.relative_permittivity),
            ("conductivity", m.conductivity_s_m),
            ("thickness", m.thickness_m),
        ]:
            ET.SubElement(mat, "float", name=key, value=str(value))
        shape = ET.SubElement(root, "shape", type="ply", id="mesh-" + name)
        ET.SubElement(shape, "string", name="filename", value=path.name)
        ET.SubElement(shape, "boolean", name="face_normals", value="true")
        ET.SubElement(shape, "ref", id=mid, name="bsdf")
    ET.ElementTree(root).write(xml, encoding="utf-8")
    return xml


@dataclass(frozen=True)
class LocalScene:
    path: Path
    digest: str
    geometry: str
    materials: str


def inspect_xml(path, *, builtin=False) -> LocalScene:
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() != ".xml" or path.stat().st_size > 4_000_000:
        raise ValueError("expected bounded scene XML")
    raw = path.read_bytes()
    if b"<!" in re.sub(rb"<!--.*?-->", b"", raw, flags=re.S):
        raise ValueError("XML declarations/DTD disabled")
    root = ET.fromstring(raw.decode("utf-8-sig"))
    meshes = {}
    total = 0
    if not builtin:
        if root.tag != "scene" or not root.findall("shape"):
            raise ValueError("no shapes")
        for node in root.iter():
            if (
                node.tag
                not in {"scene", "shape", "bsdf", "string", "float", "ref", "boolean", "rgb"}
                or (node.tag == "shape" and node.get("type") != "ply")
                or (
                    node.tag == "bsdf"
                    and node.get("type") not in {"itu-radio-material", "radio-material"}
                )
            ):
                raise ValueError("unsupported Bridge XML")
            if node.tag == "string" and node.get("name") not in {"filename", "type"}:
                raise ValueError("unknown string property")
    for item in root.iter("string"):
        if item.get("name") != "filename":
            continue
        name = item.attrib["value"]
        f = (path.parent / name).resolve(strict=True)
        if (
            not f.is_relative_to(path.parent)
            or f.suffix.lower() != ".ply"
            or ":" in name
            or "$" in name
        ):
            raise ValueError("mesh must be local relative PLY")
        total += f.stat().st_size
        if total > 256_000_000:
            raise ValueError("mesh budget exceeded")
        meshes[name] = digest(f.read_bytes())
    if not meshes:
        raise ValueError("missing mesh")
    g = digest(canonical(meshes))
    m = digest(b"".join(ET.tostring(t) for t in root.iter("bsdf")))
    return LocalScene(path, digest(raw + canonical(meshes)), g, m)


def asset_record(s, local=None):
    if s.id in ROOMS or s.id == "outdoor":
        if s.bounds_m is not None or s.screen_x_m is not None or s.surfaces:
            from .layout import triangles

            groups = triangles(s)
            mats = [m.model_dump() for _, m in groups]
            return dict(
                id=s.id,
                version=s.version,
                geometry=digest(canonical([p for p, _ in groups])),
                materials=digest(canonical(mats)),
                material_table=mats,
                source="procedural-v2",
            )
        mat = (s.material or MaterialSpec()).model_dump() if s.id in ROOMS else None
        return dict(
            id=s.id,
            version=s.version,
            geometry=digest(canonical(geom(s.id))),
            materials=digest(canonical(mat)),
            material_table=mat,
            source="procedural-v1",
        )
    if s.id in CITIES:
        # Resolving a dotted module with find_spec imports its parent, which
        # initializes Sionna and selects a Mitsuba variant before preflight.
        xml = Path(distribution("sionna-rt").locate_file(f"sionna/rt/scenes/{s.id}/{s.id}.xml"))
        local = inspect_xml(xml, builtin=True)
    if local is None:
        raise ValueError("missing local asset")
    return dict(
        id=s.id,
        version=s.version,
        geometry=local.geometry,
        materials=local.materials,
        sha256=local.digest,
        source="Sionna RT 2.2.1" if s.id in CITIES else "Bridge XML/PLY v1",
    )
