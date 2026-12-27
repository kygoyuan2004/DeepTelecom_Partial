"""The frozen campus workflow is separate from general public simulation."""

from __future__ import annotations

from .config import SimulationConfig
from .scenes import canonical, digest, inspect_xml


def check_campus(c, local, *, scene_digest, receiver_digest):
    """Recheck disk assets and every effective parameter of the legacy eight-link run.

    This is a consistency test. Only agent.admit supplies the production pins
    and grants a contract digest. Tests use a separate procedural fixture.
    """
    if (
        c.scene.id != "local"
        or local is None
        or local.digest != scene_digest
        or c.scene.asset_sha256 != scene_digest
        or len(c.transmitters) != 1
        or len(c.receivers) != 8
        or digest(canonical([r.position_m for r in c.receivers])) != receiver_digest
        or c.solver.max_depth not in (1, 2)
        or c.solver.device not in ("auto", "cpu")
    ):
        raise ValueError("outside registered campus profile")
    # Match tools/campus.py without taking any policy fields from mutable YAML.
    fixed = SimulationConfig.model_validate(
        dict(
            scene=dict(id="local", asset_sha256=scene_digest),
            radio=dict(
                frequency_hz=3.5e9, bandwidth_hz=100e6, sample_rate_hz=100e6, subcarriers=64
            ),
            transmitters=[dict(name="BS", position_m=[316, 199, 85.05])],
            receivers=[
                dict(name=f"UE{i}", position_m=r.position_m) for i, r in enumerate(c.receivers)
            ],
            solver=dict(samples=32768, max_depth=c.solver.max_depth, device=c.solver.device),
            antenna=dict(polarization="H"),
            propagation=dict(specular=True),
            outputs=["paths", "cir", "cfr", "pdp", "power"],
        )
    )
    if canonical(c.model_dump()) != canonical(fixed.model_dump()):
        raise ValueError("outside registered campus profile")
    if inspect_xml(local.path) != local:
        raise ValueError("stale campus geometry or materials on disk")
