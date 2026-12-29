from pathlib import Path

from deeptelecom.scene_import import import_scene_package, verify_scene_import


def test_scene_import_hashes_external_package(tmp_path: Path):
    source = tmp_path / "agentic_scene"
    source.mkdir()
    (source / "scene.xml").write_text("<scene version='3.0.0'></scene>\n", encoding="utf8")
    (source / "metadata.json").write_text(
        '{"name":"studio","scene":{"frequency_hz":5000000000},"rooms":[]}',
        encoding="utf8",
    )
    out = tmp_path / "imported"
    record = import_scene_package(source, out, source_system="agentic-sionna")
    assert record["schema_id"] == "deeptelecom-scene-import-v1"
    assert record["frequency_hz"] == 5e9
    receipt = verify_scene_import(out / "scene_import.json")
    assert receipt["passed"] is True
    assert receipt["checked_files"] == 2


def test_scene_import_parses_glb_header_and_osm_counts(tmp_path: Path):
    glb = tmp_path / "scene.glb"
    glb.write_bytes(b"glTF" + (2).to_bytes(4, "little") + (12).to_bytes(4, "little"))
    glb_out = tmp_path / "glb_import"
    glb_record = import_scene_package(glb, glb_out)
    assert glb_record["geometry"][0]["summary"]["version"] == 2

    osm = tmp_path / "map.osm"
    osm.write_text(
        '<osm><node id="1" lat="30.0" lon="120.0" />'
        '<node id="2" lat="30.1" lon="120.2" />'
        '<way id="3"><nd ref="1" /><nd ref="2" /></way></osm>',
        encoding="utf8",
    )
    osm_out = tmp_path / "osm_import"
    osm_record = import_scene_package(osm, osm_out)
    assert osm_record["geometry"][0]["summary"]["node_count"] == 2
    assert osm_record["geometry"][0]["summary"]["way_count"] == 1
