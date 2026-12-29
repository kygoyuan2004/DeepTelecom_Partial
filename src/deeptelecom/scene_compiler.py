"""Deterministic natural-language scene compiler with an optional agentic backend.

The compiler turns a small, readable scene request into a versioned room
specification.  It can call the upstream apartment generator when available,
and it has a dependency-free XML fallback for reproducible server jobs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element, SubElement, tostring

from .scene_geometry import convert_scene_geometry
from .scene_import import import_scene_package, verify_scene_import


SCHEMA_ID = "deeptelecom-scene-compile-v1"
_NUMBER_WORDS = {
    "one": 1,
    "a": 1,
    "an": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "one": 1,
    "一": 1,
    "两": 2,
    "二": 2,
    "三": 3,
    "四": 4,
}
_ROOMS = {
    "living_room": ("living room", "living_room", "living", "客厅", "起居室"),
    "kitchen": ("kitchen", "厨房"),
    "bedroom": ("bedroom", "bedrooms", "bed room", "卧室"),
    "bathroom": ("bathroom", "bathrooms", "bath room", "卫生间", "浴室"),
    "balcony": ("balcony", "balconies", "阳台"),
}
_DEFAULT_DIMS = {
    "living_room": (5.0, 4.0),
    "kitchen": (3.0, 4.0),
    "bedroom": (4.0, 3.5),
    "bathroom": (2.0, 3.0),
    "balcony": (3.0, 2.0),
}


@dataclass(frozen=True)
class RoomSpec:
    room_id: str
    room_type: str
    width_m: float
    depth_m: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.room_id,
            "type": self.room_type,
            "width": self.width_m,
            "depth": self.depth_m,
        }


def _count_for(prompt: str, aliases: tuple[str, ...]) -> int:
    alias = sorted(aliases, key=len, reverse=True)[0]
    escaped = "|".join(re.escape(item) for item in sorted(aliases, key=len, reverse=True))
    match = re.search(
        rf"(?:\b(one|two|three|four|a|an)\b|([一两二三四]))?\s*(\d+)?\s*(?:{escaped})",
        prompt,
        flags=re.IGNORECASE,
    )
    if not match:
        return 0
    word, chinese, numeric = match.groups()
    if numeric:
        return max(1, min(int(numeric), 12))
    if word:
        return _NUMBER_WORDS[word.lower()]
    if chinese:
        return _NUMBER_WORDS[chinese]
    return 1


def _dimensions(prompt: str, room_type: str) -> tuple[float, float]:
    aliases = _ROOMS[room_type]
    escaped = "|".join(re.escape(item) for item in sorted(aliases, key=len, reverse=True))
    patterns = (
        rf"(\d+(?:\.\d+)?)\s*(?:x|×|by)\s*(\d+(?:\.\d+)?)\s*m?\s*(?:{escaped})\b",
        rf"(?:{escaped})\s*(\d+(?:\.\d+)?)\s*(?:x|×|by)\s*(\d+(?:\.\d+)?)\s*m?",
    )
    for pattern in patterns:
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            width, depth = (float(match.group(1)), float(match.group(2)))
            if width > 0 and depth > 0:
                return width, depth
    return _DEFAULT_DIMS[room_type]


def compile_scene_prompt(
    prompt: str,
    *,
    seed: int = 42,
    geometry_source: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a natural-language room request into a deterministic contract."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("scene prompt must be a non-empty string")
    normalized = " ".join(prompt.strip().lower().split())
    rooms: list[RoomSpec] = []
    counters: dict[str, int] = {}
    for room_type, aliases in _ROOMS.items():
        count = _count_for(normalized, aliases)
        for _ in range(count):
            counters[room_type] = counters.get(room_type, 0) + 1
            suffix = counters[room_type]
            room_id = room_type.replace("_room", "") if suffix == 1 else f"{room_type.replace('_room', '')}{suffix}"
            width, depth = _dimensions(normalized, room_type)
            rooms.append(RoomSpec(room_id, room_type, width, depth))
    if not rooms:
        if any(token in normalized for token in ("room", "房间", "indoor", "室内")):
            rooms.append(RoomSpec("living", "living_room", *_DEFAULT_DIMS["living_room"]))
        elif geometry_source is not None or scene_kind == "outdoor":
            # Outdoor prompts may describe a city or road network without room
            # nouns. The geometry worker will provide the actual mesh.
            rooms = []
        else:
            raise ValueError("prompt does not contain a supported room type")
    ceiling_match = re.search(
        r"(\d+(?:\.\d+)?)\s*m(?:eters?)?\s*(?:ceiling|high|height|层高)|层高\s*(\d+(?:\.\d+)?)\s*m?",
        normalized,
        flags=re.IGNORECASE,
    )
    ceiling = float(next(group for group in ceiling_match.groups() if group)) if ceiling_match else 3.0
    frequency_match = re.search(r"(\d+(?:\.\d+)?)\s*(ghz|mhz)", normalized, flags=re.IGNORECASE)
    frequency_hz = None
    if frequency_match:
        frequency_hz = float(frequency_match.group(1)) * (1e9 if frequency_match.group(2).lower() == "ghz" else 1e6)
    scene_kind = "outdoor" if any(token in normalized for token in ("osm", "street", "outdoor", "城市", "街区")) else "indoor"
    return {
        "schema_id": SCHEMA_ID,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf8")).hexdigest(),
        "seed": int(seed),
        "scene_kind": scene_kind,
        "ceiling_m": ceiling,
        "frequency_hz": frequency_hz,
        "rooms": [room.as_dict() for room in rooms],
        "geometry_source": str(Path(geometry_source).expanduser().resolve())
        if geometry_source is not None
        else None,
        "compiler": "deeptelecom-deterministic-scene-compiler-v1",
    }


def _load_agentic_generator(agentic_repo: Path):
    path = agentic_repo / "scripts/generate_apartment.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("deeptelecom_agentic_scene_generator", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fallback_xml(rooms: list[dict[str, Any]], ceiling: float) -> tuple[str, dict[str, float]]:
    gap = 0.5
    x = 0.0
    bounds_w = 0.0
    bounds_d = 0.0
    placed = []
    for room in rooms:
        width = float(room["width"])
        depth = float(room["depth"])
        placed.append((room, x, 0.0, width, depth))
        x += width + gap
        bounds_w = max(bounds_w, x - gap)
        bounds_d = max(bounds_d, depth)
    root = Element("scene", {"version": "3.0.0"})
    SubElement(root, "integrator", {"type": "path"})
    for material_id, material_type in (
        ("concrete_mat", "concrete"),
        ("plasterboard_mat", "plasterboard"),
    ):
        bsdf = SubElement(root, "bsdf", {"type": "itu-radio-material", "id": material_id})
        SubElement(bsdf, "string", {"name": "type", "value": material_type})
    floor = SubElement(root, "shape", {"type": "rectangle", "id": "floor"})
    SubElement(floor, "ref", {"id": "concrete_mat"})
    transform = SubElement(floor, "transform", {"name": "to_world"})
    SubElement(transform, "scale", {"x": str(bounds_w / 2), "y": str(bounds_d / 2), "z": "1"})
    SubElement(transform, "translate", {"x": str(bounds_w / 2), "y": str(bounds_d / 2), "z": "0"})
    for room, x0, y0, width, depth in placed:
        for name, rotate, cx, cy, sx, sy in (
            (f"{room['id']}_south", "90", x0 + width / 2, y0, width / 2, ceiling / 2),
            (f"{room['id']}_north", "-90", x0 + width / 2, y0 + depth, width / 2, ceiling / 2),
        ):
            shape = SubElement(root, "shape", {"type": "rectangle", "id": name})
            SubElement(shape, "ref", {"id": "concrete_mat"})
            trans = SubElement(shape, "transform", {"name": "to_world"})
            SubElement(trans, "rotate", {"x": "1", "angle": rotate})
            SubElement(trans, "scale", {"x": str(sx), "y": str(sy), "z": "1"})
            SubElement(trans, "translate", {"x": str(cx), "y": str(cy), "z": str(ceiling / 2)})
    xml = '<?xml version="1.0" ?>\n' + tostring(root, encoding="unicode")
    return xml, {"width": bounds_w, "depth": bounds_d, "height": ceiling}


def compile_scene_prompt_to_package(
    prompt: str,
    out: str | Path,
    *,
    agentic_repo: str | Path | None = None,
    seed: int = 42,
    geometry_source: str | Path | None = None,
) -> dict[str, Any]:
    """Compile and render a prompt, then emit a verified scene-import manifest."""

    request = compile_scene_prompt(prompt, seed=seed, geometry_source=geometry_source)
    if request["scene_kind"] == "outdoor" and geometry_source is None:
        raise ValueError("outdoor scene compilation requires --geometry-source")
    out_path = Path(out).expanduser().resolve()
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "compile_request.json").write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    if geometry_source is not None:
        worker_out = out_path / "_geometry_worker"
        convert_scene_geometry(
            geometry_source,
            worker_out,
            frequency_hz=request["frequency_hz"],
        )
        for child in worker_out.iterdir():
            shutil.move(str(child), out_path / child.name)
        worker_out.rmdir()
        backend = "deeptelecom-scene-geometry-worker"
        metadata = {
            "type": request["scene_kind"],
            "name": "compiled-external-geometry",
            "scene": {"frequency_hz": request["frequency_hz"]},
            "rooms": request["rooms"],
            "furniture": [],
        }
        (out_path / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    else:
        generator = _load_agentic_generator(Path(agentic_repo).expanduser().resolve()) if agentic_repo else None
    if geometry_source is None and generator is not None and request["scene_kind"] == "indoor":
        generator.generate_apartment(
            [dict(room) for room in request["rooms"]],
            out_path,
            height=request["ceiling_m"],
            seed=seed,
            log=lambda _message: None,
        )
        backend = "agentic-sionna-apartment-generator"
    elif geometry_source is None:
        xml, bounds = _fallback_xml(request["rooms"], request["ceiling_m"])
        (out_path / "scene.xml").write_text(xml, encoding="utf8")
        metadata = {
            "type": request["scene_kind"],
            "name": "compiled-scene",
            "scene": {"bounds": bounds, "frequency_hz": request["frequency_hz"]},
            "rooms": request["rooms"],
            "furniture": [],
        }
        (out_path / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        (out_path / "scene_state.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        backend = "deeptelecom-stdlib-fallback"
    imported = import_scene_package(out_path, out_path / "import_manifest", source_system=backend, frequency_hz=request["frequency_hz"])
    receipt = verify_scene_import(out_path / "import_manifest" / "scene_import.json")
    result = {
        "schema_id": SCHEMA_ID,
        "request": request,
        "backend": backend,
        "package": str(out_path),
        "scene_import": imported,
        "verification": receipt,
    }
    (out_path / "compile_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    return result
