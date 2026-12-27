"""Synchronous monostatic observations of a shared moving point cloud."""

from .config import UAV, Trajectory

__all__ = [
    "UAV",
    "Trajectory",
    "simulate",
    "simulate_fleet",
    "validate_uav",
    "sample_trajectory",
    "verify_echo",
]


def sample_trajectory(path: Trajectory, samples: int, fs: float):
    """Samples, XYZ positions, velocities and a continuous speed bound on [0,samples/fs)."""
    from .point import sample_trajectory as sample

    return sample(path, samples, fs)


def simulate_fleet(config, companions: list[UAV]) -> tuple[dict, dict]:
    """Add companion targets to a single-target request without mutating it."""
    from deeptelecom.config import SimulationConfig

    if config.companions:
        raise ValueError("Companions already provided. Use simulate(config)")
    request = SimulationConfig.model_validate(
        config.model_dump() | {"companions": [u.model_dump() for u in companions]}
    )
    return simulate(request)


def verify_echo(config, data: dict) -> None:
    from .point import verify_echo as verify

    verify(config, data)


def validate_uav(config) -> None:
    from .point import check

    check(config)


def simulate(config) -> tuple[dict, dict]:
    from .point import run

    return run(config)
