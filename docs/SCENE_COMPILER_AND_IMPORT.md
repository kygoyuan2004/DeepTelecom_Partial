# Natural-language scene compilation and import

DeepTelecom now provides a deterministic `deeptelecom-scene-compile-v1`
contract.  It parses room counts, room dimensions, ceiling height, frequency,
and indoor/outdoor intent from a short prompt.  An optional agentic-sionna
backend renders multi-room XML and metadata.  The standard-library fallback
keeps the same contract when the optional generator is unavailable.

```bash
PYTHONPATH=src python scripts/compile_scene_prompt.py \
  "Build an apartment with a living room, a kitchen, two bedrooms and a bathroom, with a 2.7 m ceiling at 5 GHz" \
  --agentic-repo /path/to/agentic-sionna \
  --out outputs/compiled-apartment
```

The output contains `compile_request.json`, `compile_result.json`, a Sionna
XML scene, metadata, and a nested `import_manifest/scene_import.json`.

`scene-import-v1` accepts XML, GLB, glTF, OBJ, PLY, OSM XML, and OSM PBF
packages.  It records SHA256 hashes and format-level facts.  GLB headers,
glTF JSON counts, OBJ/PLY vertex counts, and OSM node/way counts plus WGS84
bounding boxes are checked without requiring a mesh or map dependency.  The
explicit geometry worker converts triangle GLB/glTF meshes and OSM XML
building/highway ways to OBJ plus a Sionna XML scene.  This keeps conversion
auditable and avoids silently replacing a missing mesh with an analytical
channel.  OSM PBF, sparse glTF accessors, and non-triangle extensions remain
delegated to an optional worker.

```bash
PYTHONPATH=src python scripts/import_scene_package.py \
  /path/to/scene-package \
  --source-system agentic-sionna \
  --out outputs/imported-scene
```

To make a directly loadable Sionna scene from a single external geometry file,
run the explicit conversion step.

```bash
PYTHONPATH=src python scripts/convert_scene_geometry.py \
  /path/to/city.osm \
  --out outputs/city-sionna \
  --frequency-hz 5000000000
```

The conversion receipt is `geometry_conversion.json`, and the generated XML is
`scene.xml` with OBJ meshes under `meshes/`.

The scene compiler is intentionally deterministic.  An LLM can be placed in
front of it later, but the physical worker receives the structured contract,
not free-form text.

An outdoor prompt can use the same compiler with an explicit geometry source.
The prompt supplies the scene intent and the worker supplies the mesh.

```bash
PYTHONPATH=src python scripts/compile_scene_prompt.py \
  "Build an outdoor city street scene at 5 GHz" \
  --geometry-source /path/to/city.osm \
  --out outputs/compiled-city
```
