from pathlib import Path

from deeptelecom.scene_compiler import compile_scene_prompt, compile_scene_prompt_to_package


def test_scene_prompt_compiler_extracts_rooms_dimensions_and_frequency():
    request = compile_scene_prompt(
        "Build an apartment with a 6 by 4.5 m living room, two bedrooms, a kitchen, 2.7 m ceiling at 5 GHz"
    )
    assert request["scene_kind"] == "indoor"
    assert request["ceiling_m"] == 2.7
    assert request["frequency_hz"] == 5e9
    assert len(request["rooms"]) == 4
    assert request["rooms"][0]["width"] == 6.0


def test_scene_prompt_compiler_renders_and_imports_with_agentic_generator(tmp_path: Path):
    repo = Path(__file__).parents[3] / ".tmp" / "agentic-sionna"
    if not (repo / "scripts/generate_apartment.py").is_file():
        return
    result = compile_scene_prompt_to_package(
        "Build a studio with a living room and bathroom at 5 GHz",
        tmp_path / "compiled",
        agentic_repo=repo,
    )
    assert result["verification"]["passed"] is True
    assert (tmp_path / "compiled" / "scene.xml").is_file()
    assert (tmp_path / "compiled" / "import_manifest" / "scene_import.json").is_file()


def test_scene_prompt_accepts_external_outdoor_geometry(tmp_path: Path):
    osm = tmp_path / "city.osm"
    osm.write_text(
        '<osm><node id="1" lat="30.0" lon="120.0"/><node id="2" lat="30.0" lon="120.001"/>'
        '<node id="3" lat="30.001" lon="120.001"/><node id="4" lat="30.001" lon="120.0"/>'
        '<way id="5"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>'
        '<tag k="building" v="yes"/></way></osm>',
        encoding="utf8",
    )
    result = compile_scene_prompt_to_package(
        "Build an outdoor city street scene at 5 GHz",
        tmp_path / "compiled-city",
        geometry_source=osm,
    )
    assert result["request"]["scene_kind"] == "outdoor"
    assert result["backend"] == "deeptelecom-scene-geometry-worker"
    assert (tmp_path / "compiled-city" / "scene.xml").is_file()
