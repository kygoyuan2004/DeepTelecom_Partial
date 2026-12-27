"""Incrementally verified immutable shards. A batch is a list of complete configs."""

from pathlib import Path

from .bundle import generate, hash_file, load, read, write
from .config import validate
from .scenes import canonical, digest


def generate_batch(configs, out, *, resume=False, local_scene=None):
    root = Path(out)
    configs = list(configs)
    if not 1 <= len(configs) <= 256:
        raise ValueError("expected 1..256 config shards")
    identities = []
    for c in configs:
        validate(c, local_scene=local_scene)
        identities.append(digest(canonical(c.model_dump())))
    root.mkdir(exist_ok=resume, parents=True)
    index = root / "shards.json"
    if index.exists():
        if read(index) != identities:
            raise ValueError("batch identity changed")
    elif any(root.iterdir()):
        raise ValueError("foreign batch")
    else:
        write(index, identities)
    items = []
    prior = {}
    for i, c in enumerate(configs):
        key = digest(canonical(c.model_dump(exclude={"weather", "outputs"})))
        path = root / f"{i:05}"
        marker = path.with_suffix(".receipt.json")
        if path.exists():
            if not resume:
                raise FileExistsError(path)
            b = load(path)
            if b.manifest["resolved_sha256"] != identities[i]:
                raise ValueError("stale shard")
        else:
            if marker.exists():
                raise ValueError("shard disappeared")
            b = generate(c, parent=prior.get(key), local_scene=local_scene)
            b.export(path)
        entry = {
            "shard": path.name,
            "run_id": b.manifest["run_id"],
            "manifest_sha256": hash_file(path / "run_manifest.json"),
        }
        if marker.exists():
            if read(marker) != entry:
                raise ValueError("changed shard")
        else:
            write(marker, entry)
        prior[key] = path
        items.append(entry)
    return items


def verified_shards(path, identities):
    """Stream complete, pinned batches in order, with no unlisted receipt or bundle."""
    from .joint_artifacts import safe_dir

    path = Path(path)
    identities = list(identities)
    if not 1 <= len(identities) <= 256:
        raise ValueError("expected 1..256 config shards")
    expected = {"shards.json"}
    for i in range(len(identities)):
        expected.update((f"{i:05}", f"{i:05}.receipt.json"))
    safe_dir(path, expected, complete=True)
    if read(path / "shards.json") != identities:
        raise ValueError("unexpected environmental shard schedule")
    for i, key in enumerate(identities):
        base = path / f"{i:05}"
        bundle = load(base)
        if bundle.manifest["resolved_sha256"] != key:
            raise ValueError("environment model or geometry mismatch")
        row = dict(
            shard=base.name,
            run_id=bundle.manifest["run_id"],
            manifest_sha256=hash_file(base / "run_manifest.json"),
        )
        if row != read(base.with_suffix(".receipt.json")):
            raise ValueError("RT shard receipt mismatch")
        yield bundle, row
