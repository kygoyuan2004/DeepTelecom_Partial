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
bounding boxes are checked without requiring a mesh or map dependency.  A
downstream Sionna worker remains responsible for geometry conversion and
ray-tracing execution.  The importer records that execution as pending until
the worker returns a receipt.

```bash
PYTHONPATH=src python scripts/import_scene_package.py \
  /path/to/scene-package \
  --source-system agentic-sionna \
  --out outputs/imported-scene
```

The scene compiler is intentionally deterministic.  An LLM can be placed in
front of it later, but the physical worker receives the structured contract,
not free-form text.
