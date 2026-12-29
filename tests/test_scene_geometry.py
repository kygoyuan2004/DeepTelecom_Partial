import json
import struct
from pathlib import Path

from deeptelecom.scene_geometry import convert_scene_geometry, gltf_to_mesh


def _write_triangle_glb(path: Path) -> None:
    positions = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    indices = struct.pack("<3H", 0, 1, 2)
    binary = positions + indices
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    raw_json = json.dumps(document, separators=(",", ":")).encode("utf8")
    raw_json += b" " * ((4 - len(raw_json) % 4) % 4)
    binary += b"\0" * ((4 - len(binary) % 4) % 4)
    total = 12 + 8 + len(raw_json) + 8 + len(binary)
    path.write_bytes(
        b"glTF" + struct.pack("<II", 2, total)
        + struct.pack("<II", len(raw_json), 0x4E4F534A) + raw_json
        + struct.pack("<II", len(binary), 0x004E4942) + binary
    )


def test_glb_to_sionna_package(tmp_path: Path):
    source = tmp_path / "triangle.glb"
    _write_triangle_glb(source)
    mesh = gltf_to_mesh(source)
    assert len(mesh.vertices) == 3
    assert len(mesh.faces) == 1
    result = convert_scene_geometry(source, tmp_path / "converted", frequency_hz=5e9)
    assert result["face_count"] == 1
    assert (tmp_path / "converted" / "scene.xml").is_file()
    assert (tmp_path / "converted" / "meshes" / "scene.obj").is_file()


def test_osm_to_sionna_package(tmp_path: Path):
    source = tmp_path / "map.osm"
    source.write_text(
        '<osm><node id="1" lat="30.0" lon="120.0" />'
        '<node id="2" lat="30.0" lon="120.001" />'
        '<node id="3" lat="30.001" lon="120.001" />'
        '<node id="4" lat="30.001" lon="120.0" />'
        '<way id="5"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>'
        '<tag k="building" v="yes"/><tag k="building:levels" v="2"/></way></osm>',
        encoding="utf8",
    )
    result = convert_scene_geometry(source, tmp_path / "converted")
    assert result["building_count"] == 1
    assert (tmp_path / "converted" / "meshes" / "buildings.obj").is_file()

