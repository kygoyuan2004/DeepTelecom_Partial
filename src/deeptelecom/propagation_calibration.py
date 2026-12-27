"""Single-frequency path loss in dB, with optional non-negative obstruction costs.

Call fit on training locations only. Each observation has equal weight. The fit
does not change ray-tracing material parameters or the validation of any scene.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import Field, model_validator
from scipy.constants import c
from scipy.optimize import nnls

from .base import Strict

Counts = Mapping[str, ArrayLike]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")]


class Calibration(Strict, frozen=True):
    """Serializable training result. No coefficient can be learned for an absent feature."""

    schema_id: Literal["indoor-path-loss-v1"] = "indoor-path-loss-v1"
    frequency_hz: float = Field(gt=0)
    bias_db: float
    loss_per_crossing_db: dict[Name, Annotated[float, Field(ge=0)]]
    absent_in_training: tuple[Name, ...]
    observations: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_features(self):
        missing = set(self.absent_in_training)
        if len(missing) != len(self.absent_in_training) or any(
            self.loss_per_crossing_db.get(key) != 0 for key in missing
        ):
            raise ValueError("Unsupported features must be unique with zero coefficients")
        if self.observations <= len(self.loss_per_crossing_db) - len(missing):
            raise ValueError("Underdetermined calibration")
        return self


def _vector(values: ArrayLike, name: str) -> np.ndarray:
    a = np.asarray(values)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iuf":
        raise ValueError(f"Expected a nonempty real vector for {name}")
    x = a.astype(float, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite {name}")
    return x


def free_space_db(distance_m: ArrayLike, frequency_hz: float) -> np.ndarray:
    """Isotropic Friis path loss at the provided three-dimensional distances."""
    distance = _vector(distance_m, "distance_m")
    if np.any(distance <= 0):
        raise ValueError("Positive distances required")
    f = _vector([frequency_hz], "frequency_hz")[0]
    if f <= 0:
        raise ValueError("Positive carrier frequency required")
    return 20 * (np.log10(distance) + np.log10(f) + np.log10(4 * np.pi / c))


def _features(counts: Counts | None, n: int) -> tuple[list[str], np.ndarray]:
    if counts is None:
        return [], np.empty((n, 0))
    if not isinstance(counts, Mapping) or any(not isinstance(k, str) for k in counts):
        raise ValueError("Provide named crossing counts")
    names = sorted(counts)
    matrix = np.empty((n, len(names)))
    for i, name in enumerate(names):
        x = _vector(counts[name], name)
        if x.size != n or np.any(x < 0) or np.any(x != np.floor(x)):
            raise ValueError(f"Expected {n} nonnegative integer counts for {name}")
        matrix[:, i] = x
    return names, matrix


def fit(
    distance_m: ArrayLike,
    measured_loss_db: ArrayLike,
    counts: Counts | None = None,
    *,
    frequency_hz: float,
) -> Calibration:
    """Minimize squared dB error. Omit counts to fit only a shared signed offset."""
    baseline = free_space_db(distance_m, frequency_hz)
    observed = _vector(measured_loss_db, "measured_loss_db")
    if observed.shape != baseline.shape or np.any(observed <= 0):
        raise ValueError("Supply one positive path loss for every distance")
    residual = observed - baseline
    names, x = _features(counts, baseline.size)
    active = x.any(axis=0)
    costs = np.zeros(len(names))
    if active.any():
        # Eliminate the unconstrained intercept before solving for nonnegative slopes.
        design = x[:, active] - x[:, active].mean(axis=0)
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("Obstruction counts and bias are not separately identifiable")
        costs[active], _ = nnls(design, residual - residual.mean())
    return Calibration(
        frequency_hz=float(frequency_hz),
        bias_db=float(np.mean(residual - x @ costs)),
        loss_per_crossing_db=dict(zip(names, costs.tolist(), strict=True)),
        absent_in_training=tuple(
            name for name, present in zip(names, active, strict=True) if not present
        ),
        observations=len(residual),
    )


def predict(
    model: Calibration,
    distance_m: ArrayLike,
    counts: Counts | None = None,
    *,
    allow_unsupported: bool = False,
) -> np.ndarray:
    """Predict dB loss. Applying zero to unseen obstacles requires explicit opt-in."""
    model = Calibration.model_validate(model.model_dump())
    baseline = free_space_db(distance_m, model.frequency_hz)
    names, x = _features(counts, baseline.size)
    if set(names) != model.loss_per_crossing_db.keys():
        raise ValueError("Names must match the fitted obstruction features")
    if allow_unsupported is not True and any(
        x[:, i].any() and k in model.absent_in_training for i, k in enumerate(names)
    ):
        raise ValueError("Unseen obstruction. Use allow_unsupported=True for zero cost")
    prediction = (
        baseline + model.bias_db + x @ np.array([model.loss_per_crossing_db[k] for k in names])
    )
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite path loss")
    return prediction
