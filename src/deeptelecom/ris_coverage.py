"""Carrier coverage with a single physical panel program at every probe location."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import Field, model_validator

from .base import Strict
from .bundle import generate, hash_file, load, read, write
from .channels import C, db
from .config import validate
from .layout import bounds
from .ris import RISBackend, _direct, _legs, _reference
from .ris_visibility import screens


class CoverageGrid(Strict, frozen=True):
    x_m: list[float] = Field(min_length=2, max_length=2)
    y_m: list[float] = Field(min_length=2, max_length=2)
    z_m: float = Field(gt=0, le=100000)
    columns: int = Field(default=81, ge=2, le=1024)
    rows: int = Field(default=61, ge=2, le=1024)
    threshold_dbm: float = Field(default=-80, ge=-300, le=70)

    @model_validator(mode="after")
    def check(self):
        for limits in self.x_m, self.y_m:
            if not -1e5 <= limits[0] < limits[1] <= 1e5:
                raise ValueError("increasing x_m and y_m extent required")
        return self


def coverage(c, grid: CoverageGrid):
    """Probe coordinates refer to the reference receive port, not the array centroid."""
    return _compute(c, grid, RISBackend().solve(c))


def _compute(c, grid, d):
    validate(c)
    grid = CoverageGrid.model_validate(grid.model_dump())
    p = c.ris
    n = p.rows * p.columns
    count = grid.rows * grid.columns
    if count > 262144 or n * count > 60_000_000 or n * count * len(c.scene.surfaces) > 250_000_000:
        raise ValueError("coverage budget exceeded")
    x = np.linspace(*grid.x_m, grid.columns)
    y = np.linspace(*grid.y_m, grid.rows)
    xs, ys = np.meshgrid(x, y)
    positions = np.column_stack((xs.ravel(), ys.ravel(), np.full(count, grid.z_m)))
    fc = c.radio.frequency_hz
    r, _, t, u = _reference(c)
    node, probe = c.transmitters[t], c.receivers[r]
    tx = d["tx_port_m"][t, u]
    xyz = d["element_m"]
    guard = C / fc
    # Never count geometrically undefined pixels as power outages.
    valid = ((positions - p.position_m) @ p.normal >= guard) & (
        np.linalg.norm(positions - tx, axis=1) >= guard
    )
    if c.scene.id != "outdoor":
        lo, hi = bounds(c.scene)
        valid &= np.all((positions > lo) & (positions < hi), axis=1)
    for lo, hi in screens(c.scene):
        valid &= ~np.all((positions >= lo - 1e-8) & (positions <= hi + 1e-8), axis=1)
    if not valid.any():
        raise ValueError("no valid probes in the front half-space")
    ix = np.flatnonzero(valid)
    f = np.array([fc])
    _, _, first = _legs(c, c.antenna, node, tx, xyz, f)
    aperture = first[0] * d["carrier_response"]
    direct = np.zeros(count, complex)
    total = np.zeros(count, complex)
    step = max(1, 60000 // n)
    for i in range(0, len(ix), step):
        k = ix[i : i + step]
        _, _, last = _legs(c, c.rx_array, probe, positions[k], xyz, f)
        _, _, h0 = _direct(c, node, probe, tx, positions[k], f)
        direct[k] = h0[:, 0]
        total[k] = direct[k] + np.sum(last[:, 0] * aperture, axis=1)
    power = c.radio.power_dbm if node.power_dbm is None else node.power_dbm
    shape = (grid.rows, grid.columns)
    h0 = direct.reshape(shape)
    h = total.reshape(shape)
    return dict(
        x_m=x,
        y_m=y,
        z_m=np.asarray(grid.z_m),
        valid=valid.reshape(shape),
        off_cfr=h0,
        selected_cfr=h,
        off_dbm=power + db(abs(h0) ** 2),
        selected_dbm=power + db(abs(h) ** 2),
    )


def summarize(grid, data):
    valid = data["valid"]
    threshold = grid.threshold_dbm
    a = (data["off_dbm"] >= threshold) & valid
    b = (data["selected_dbm"] >= threshold) & valid
    both = valid & np.isfinite(data["off_dbm"]) & np.isfinite(data["selected_dbm"])
    diff = data["selected_dbm"][both] - data["off_dbm"][both]
    n = int(valid.sum())
    return dict(
        valid_probes=n,
        excluded_probes=int((~valid).sum()),
        above_threshold_off=int(a.sum()),
        above_threshold_selected=int(b.sum()),
        new_service=int((b & ~a).sum()),
        lost_service=int((a & ~b).sum()),
        fraction_off=float(a.sum() / n),
        fraction_selected=float(b.sum() / n),
        finite_pairs=int(both.sum()),
        median_change_db=float(np.median(diff)) if diff.size else None,
        peak_selected_dbm=float(data["selected_dbm"][valid].max())
        if b.any() or np.isfinite(data["selected_dbm"][valid]).any()
        else None,
    )


def export_map(c, grid, out):
    ref = generate(c)
    data = _compute(c, grid, ref.data)
    ref.export(out / "reference")
    np.savez_compressed(out / "map.npz", **data)
    report = dict(
        schema_id="deeptelecom-ris-map-v1",
        grid=grid.model_dump(),
        axes=["y", "x"],
        scope="Carrier power at a single receive port. One command shared over every pixel. Mask out valid=false.",
        physical_validation="unvalidated",
        summary=summarize(grid, data),
        reference_sha256=hash_file(out / "reference/run_manifest.json"),
        map_sha256=hash_file(out / "map.npz"),
    )
    write(out / "map.json", report)
    return report


def verify_map(path):
    path = Path(path)
    report = read(path / "map.json")
    if (
        report["schema_id"] != "deeptelecom-ris-map-v1"
        or report["axes"] != ["y", "x"]
        or report["physical_validation"] != "unvalidated"
        or report["reference_sha256"] != hash_file(path / "reference/run_manifest.json")
        or report["map_sha256"] != hash_file(path / "map.npz")
    ):
        raise ValueError("coverage metadata or file hash changed")
    ref = load(path / "reference")
    grid = CoverageGrid.model_validate(report["grid"])
    data = _compute(ref.config, grid, ref.data)
    with np.load(path / "map.npz", allow_pickle=False) as raw:
        if set(raw.files) != set(data):
            raise ValueError("coverage tensor keys changed")
        for key, expected in data.items():
            if expected.shape != raw[key].shape or expected.dtype.kind != raw[key].dtype.kind:
                raise ValueError("coverage shape or type changed")
            np.testing.assert_allclose(raw[key], expected, rtol=1e-10, atol=1e-14, equal_nan=False)
        if summarize(grid, raw) != report["summary"]:
            raise ValueError("invalid map statistics")
    return report["summary"]
