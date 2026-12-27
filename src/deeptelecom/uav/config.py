"""Passive quadrotors in the same Z-up metre coordinate frame."""

import csv
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from deeptelecom.base import Strict

Position = Annotated[
    list[Annotated[float, Field(ge=-1e6, le=1e6)]], Field(min_length=3, max_length=3)
]


class Trajectory(Strict):
    kind: Literal["hover", "linear", "bezier", "waypoint"]
    points_m: list[Position] = Field(min_length=1, max_length=4096)
    times_s: list[float] | None = Field(default=None, min_length=2, max_length=4096)
    max_speed_m_s: float = Field(60, gt=0, le=150)
    interpolation: Literal["linear", "smooth"] = Field(
        "linear", description="Waypoint only. Smooth uses a cubic with zero velocity at every knot."
    )

    @classmethod
    def from_csv(cls, path: str | Path, **kwargs) -> "Trajectory":
        """Explicit local import. Embed the validated waypoints, never the input path."""
        with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            if next(rows, []) != ["time_s", "x_m", "y_m", "z_m"]:
                raise ValueError("Expected CSV header time_s,x_m,y_m,z_m")
            points, times = [], []
            for row in rows:
                if len(row) != 4 or len(times) >= 4096:
                    raise ValueError("Expected up to 4096 rows, four numeric columns")
                t, x, y, z = map(float, row)
                times.append(t)
                points.append([x, y, z])
            return cls(kind="waypoint", points_m=points, times_s=times, **kwargs)

    @model_validator(mode="after")
    def check_points(self) -> "Trajectory":
        n = len(self.points_m)
        limits = {"hover": [1], "linear": [2], "bezier": [3, 4]}
        if self.kind == "waypoint":
            if not self.times_s or len(self.times_s) != n or self.times_s[0] != 0:
                raise ValueError("Each waypoint needs a time_s, starting at zero")
            if np.any(np.diff(self.times_s) <= 0):
                raise ValueError("Waypoint times must strictly increase")
        elif self.interpolation != "linear":
            raise ValueError("Smooth interpolation applies only to timestamped waypoints")
        elif self.times_s is not None or n not in limits[self.kind]:
            raise ValueError(f"{self.kind} expects {limits[self.kind]} points and no times")
        if np.any(np.asarray(self.points_m)[:, 2] <= 0):
            raise ValueError("UAV altitude must be positive")
        if self.kind in ("linear", "waypoint") and np.any(
            np.linalg.norm(np.diff(self.points_m, axis=0), axis=1) == 0
        ):
            raise ValueError("Use hover for stationary motion")
        return self


class UAV(Strict):
    name: str = Field("quad", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    body_model: Literal["quadrotor"] = "quadrotor"
    trajectory: Trajectory
    samples: int = Field(2048, ge=48, le=16384)
    rotor_rpm: float = Field(1500, gt=0, le=30000)
    rotor_rpm_offsets: list[float] = Field(
        [0.0, 0.0, 0.0, 0.0],
        min_length=4,
        max_length=4,
        description="Per-rotor increment to rotor_rpm",
    )
    rotor_directions: list[Annotated[int, Field(ge=-1, le=1)]] = Field(
        [1, 1, 1, 1], min_length=4, max_length=4, description="+1 or -1 about body +Z"
    )
    rotor_phase_offsets_deg: list[Annotated[float, Field(ge=-360, le=360)]] = Field(
        [0.0, 90.0, 180.0, 270.0], min_length=4, max_length=4
    )
    body_weight: float = Field(1.0, ge=0, le=100)
    blade_weight: float = Field(
        0.18, ge=0, le=100, description="Per blade, distributed uniformly over points"
    )
    arm_m: float = Field(0.08, gt=0, le=2, description="Centre offset along each body axis")
    blade_radius_m: float = Field(0.02, gt=0, le=2)
    blades: int = Field(2, ge=1, le=6)
    points_per_blade: int = Field(3, ge=1, le=16)
    pitch_deg: float = Field(0.0, ge=-90, le=90)
    pitch_rate_deg_s: float = Field(0.0, ge=-720, le=720)
    yaw_deg: float = Field(0.0, ge=-360, le=360)
    yaw_rate_deg_s: float = Field(0.0, ge=-720, le=720)
    roll_deg: float = Field(0.0, ge=-180, le=180)
    roll_rate_deg_s: float = Field(0.0, ge=-720, le=720)
    window: int = Field(48, ge=4, le=2048)
    overlap: int = Field(36, ge=0, le=2047)
    nfft: int = Field(512, ge=4, le=4096)

    @model_validator(mode="after")
    def check_rotor(self) -> "UAV":
        if self.blade_radius_m >= self.arm_m:
            raise ValueError("Rotor discs must not overlap")
        if not (self.body_weight or self.blade_weight):
            raise ValueError("At least one scattering weight must be positive")
        if 0 in self.rotor_directions:
            raise ValueError("Each rotor direction must be +1 or -1")
        if any(not 0 < self.rotor_rpm + x <= 30000 for x in self.rotor_rpm_offsets):
            raise ValueError("Each rotor speed must be in (0, 30000] RPM")
        if self.overlap >= self.window or self.window > min(self.samples, self.nfft):
            raise ValueError("Require overlap < window <= min(samples, nfft)")
        return self
