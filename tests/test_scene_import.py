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
