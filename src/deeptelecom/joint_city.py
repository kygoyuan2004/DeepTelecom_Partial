"""Bounded segment queries against the same built-in city as the specular solver."""

from contextlib import contextmanager

import numpy as np

from .channels import rt_runtime
from .city_limits import match_crop
from .config import CITIES, capabilities
from .ris_visibility import _overlay
from .scenes import asset_record


class CityVisibility:
    """Finite opaque segments at the mesh solver precision. No infinite rays."""

    def __init__(self, c):
        if capabilities()["sionna_rt"] != "2.2.1":
            raise ValueError("city visibility requires Sionna RT 2.2.1")
        rt = rt_runtime(c.rt.device)
        import mitsuba as mi

        self.mi = mi
        self.record = asset_record(c.link.scene)
        self.scene = rt.load_scene(getattr(rt.scene, c.link.scene.id))
        match_crop(c.link.scene.id, self.scene)
        bbox = self.scene.mi_scene.bbox()
        self.low = np.array(bbox.min)[:2]
        self.high = np.array(bbox.max)[:2]
        self.tested = self.blocked = 0

    def __call__(self, start, end):
        left, right = np.broadcast_arrays(
            np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        )
        shape = left.shape[:-1]
        a, b = left.reshape(-1, 3), right.reshape(-1, 3)
        # The crop of the scene has open edges. Do not silently treat the outside as LOS.
        for points in (a, b):
            if np.any(points[:, :2] < self.low) or np.any(points[:, :2] > self.high):
                raise ValueError("joint segments outside city XY bounding box")
        clear = np.empty(len(a), dtype=bool)
        mi = self.mi
        for i in range(0, len(a), 65536):
            s = slice(i, i + 65536)
            delta = b[s] - a[s]
            length = np.linalg.norm(delta, axis=-1)
            if np.min(length, initial=1.0) < 0.001:
                raise ValueError("city visibility query too short")
            # Leave the first/last tenth of a millimetre out to avoid endpoint self-hits.
            eps = np.maximum(1e-4 / length, np.finfo(np.float32).eps * 2)
            origin = a[s] + eps[:, None] * delta
            ray = mi.Ray3f(mi.Point3f(origin.T), mi.Vector3f(delta.T))
            ray.maxt = mi.Float(1.0 - 2 * eps)
            clear[s] = ~self.scene.mi_scene.ray_test(ray).numpy()
        self.tested += len(clear)
        self.blocked += int((~clear).sum())
        return clear.reshape(shape)


class _Journal:
    """Record the mesh decisions, so a reader does not need the original GPU.

    Each frame starts with a digest of the ordered endpoint pairs to micrometre
    precision, including their shape. The bit count follows from those pairs.
    The file carries no executable content or external scene reference.
    """

    def __init__(self, c, root, generate, retrace_device, assets):
        import io

        from .bundle import read

        self.path = root / "visibility.bin"
        self.generate = generate
        self.calls = self.tested = self.blocked = 0
        self.city = c.link.scene.id
        self.engine = None
        if generate or retrace_device is not None:
            from copy import deepcopy

            target = deepcopy(c)
            if retrace_device is not None:
                if retrace_device not in ("cpu", "gpu"):
                    raise ValueError("retrace_device requires cpu or gpu")
                target.rt.device = retrace_device
            self.engine = CityVisibility(target)
        if generate:
            self.store = io.BytesIO()
            self.store.write(b"DT-VIS\x01")
            self.record = self.engine.record
        else:
            self.record = (
                assets
                if assets is not None
                else read(root / "environment" / "00000" / "run_manifest.json")["scene"]
            )
            if self.engine is not None and self.record != self.engine.record:
                raise ValueError("different mesh assets for visibility verification")
            if self.path.stat().st_size > 64 * 1024**2:
                raise ValueError("oversized visibility journal")
            self.store = io.BytesIO(self.path.read_bytes())
            if self.store.read(7) != b"DT-VIS\x01":
                raise ValueError("invalid visibility header")

    def __call__(self, start, end):
        import hashlib

        from .city_limits import check_crop

        left, right = np.broadcast_arrays(
            np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        )
        shape = left.shape[:-1]
        signature = hashlib.sha256(np.asarray(left.shape, dtype="<i8").tobytes())
        for p in (left, right):
            check_crop(self.city, p)
            for block in np.array_split(p.reshape(-1, 3), 1 + p.size // 196608):
                if not np.isfinite(block).all():
                    raise ValueError("invalid visibility endpoints")
                signature.update(np.rint(block * 1e6).astype("<i8").tobytes())
        key = signature.digest()
        if self.generate:
            result = self.engine(left, right)
            self.store.write(key)
            self.store.write(np.packbits(result).tobytes())
            if self.store.tell() > 64 * 1024**2:
                raise ValueError("visibility journal would exceed the storage budget")
        else:
            if self.store.read(32) != key:
                raise ValueError("visibility endpoints changed")
            count = left.size // 3
            data = self.store.read((count + 7) // 8)
            if len(data) != (count + 7) // 8:
                raise ValueError("truncated visibility journal")
            mask = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
            if mask[count:].any():
                raise ValueError("nonzero padding in visibility journal")
            result = mask[:count].astype(bool).reshape(shape)
            if self.engine is not None and not np.array_equal(self.engine(left, right), result):
                raise ValueError("mesh visibility retrace differs from original decisions")
        self.calls += 1
        self.tested += result.size
        self.blocked += int((~result).sum())
        return result

    def finish(self):
        from .joint_artifacts import atomic
        from .scenes import digest

        if self.generate:
            atomic(self.path, lambda f: f.write(self.store.getbuffer()))
        elif self.store.read(1):
            raise ValueError("trailing visibility decisions")
        return dict(
            sha256=digest(self.store.getvalue()),
            bytes=self.store.tell(),
            queries=self.calls,
            endpoint_resolution_m=1e-6,
        )


@contextmanager
def overlay(c, root=None, *, generate=True, retrace_device=None, assets=None):
    if c.link.scene.id not in CITIES:
        if retrace_device is not None:
            raise ValueError("retrace_device needs a joint city")
        yield None
        return
    tester = (
        CityVisibility(c) if root is None else _Journal(c, root, generate, retrace_device, assets)
    )
    token = _overlay.set(tester)
    try:
        yield tester
    finally:
        _overlay.reset(token)
