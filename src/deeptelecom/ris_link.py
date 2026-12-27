"""Calibrate time-gated S21 magnitude in dB from RIS channel and pointing geometry."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import least_squares

from .base import Strict
from .ris import _reference
from .ris_flight import check_flight_config, flight_channel
from .scenes import canonical, digest


def instrument_key(c):
    p = c.ris
    fields = (
        "rows",
        "columns",
        "spacing_m",
        "row_spacing_m",
        "fill_factor",
        "amplitude",
        "bits",
        "phase_error_rad",
        "amplitude_scale",
        "response_table",
    )
    return digest(
        canonical(
            dict(
                panel=p.model_dump(include=set(fields) | {"device_id"}),
                tx=c.antenna.model_dump(),
                rx=c.rx_array.model_dump(),
                frequency_hz=c.radio.frequency_hz,
            )
        )
    )


def site_key(c, aim_m):
    r, v, t, u = _reference(c)
    return digest(
        canonical(
            dict(
                tx=c.transmitters[t].model_dump(),
                rx=c.receivers[r].model_dump(),
                ports=[u, v],
                aim_m=np.asarray(aim_m, float).tolist(),
                normal=c.ris.normal,
                column=c.ris.column_axis,
                roll=c.ris.roll_rad,
                weather=c.weather.model_dump(),
            )
        )
    )


def link_observables(c, track, aim_m):
    """Calculate complex field and squared sum of angular offsets in deg²."""
    aim = np.asarray(aim_m, float)
    if aim.shape != (3,) or not np.isfinite(aim).all():
        raise ValueError("aim_m must be a 3-vector")
    h = flight_channel(c, track)
    rx, _, tx, _ = _reference(c)
    angle_sq = np.zeros(len(track.time_s))
    for site in (c.transmitters[tx], c.receivers[rx]):
        bore = aim - site.position_m
        ray = track.position_m - site.position_m
        if np.linalg.norm(bore) == 0:
            raise ValueError("aim coincides with station")
        angle = np.arctan2(np.linalg.norm(np.cross(bore, ray), axis=1), ray @ bore)
        angle_sq += np.rad2deg(angle) ** 2
    return h, angle_sq


def magnitude_db(h, *, allow_null=False):
    value = np.abs(np.asarray(h))
    if not np.isfinite(value).all() or (not allow_null and np.any(value <= 0)):
        raise ValueError("time-gated magnitude must have a nonzero finite reference")
    with np.errstate(divide="ignore"):
        return 20 * np.log10(value)


def _power_sum(level, floor_db):
    if floor_db is None:
        return level
    scale = np.log(10.0) / 10.0
    return np.logaddexp(scale * level, scale * floor_db) / scale


def _signal_hash(levels):
    normalized = np.array(levels, dtype="<f8", copy=True)
    normalized[normalized == 0] = 0.0
    return digest(normalized.tobytes())


def _training_hashes(measured, groups):
    # Preserve the collection order in each group, including interleaved rows.
    by_group = {}
    for idx, name in enumerate(groups):
        by_group.setdefault(name, []).append(idx)
    return sorted(
        {
            _signal_hash(measured),
            *(_signal_hash(measured[indices]) for indices in by_group.values()),
        }
    )


def _error_scores(predicted, measured):
    if not np.isfinite(predicted).all():
        raise ValueError("cannot score a non-finite signal level without a measurement floor")
    delta = predicted - measured
    return dict(
        n=len(delta),
        mae_db=float(np.mean(abs(delta))),
        rmse_db=float(np.sqrt(np.mean(delta**2))),
        p90_db=float(np.quantile(abs(delta), 0.9)),
        signed_mean_db=float(delta.mean()),
    )


class LinkCalibration(Strict, frozen=True):
    """Effective gain in one reference chain. The slope is constrained to nonnegative attenuation."""

    schema_id: Literal["deeptelecom-ris-link-v1"] = "deeptelecom-ris-link-v1"
    instrument_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    observation_sha256: list[str] | None = Field(default=None, min_length=1)
    training_median_db: float | None = None
    source_id: str = Field(min_length=1, max_length=256)
    group_ids: list[str] = Field(min_length=1)
    nominal_gain_db: float
    bias_db: float
    pointing_db_per_deg2: float = Field(ge=0, le=0.12)
    max_angle_sq_deg2: float = Field(ge=0)

    background_db: float | None = Field(default=None, ge=-300, le=0)

    sensitivity: float = Field(default=1, ge=0, le=1)
    site_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    command_family: Literal["passive_zero", "programmed"] | None = None
    min_signal_db: float | None = None
    max_signal_db: float | None = None

    @model_validator(mode="after")
    def protocol(self):
        fingerprints = self.observation_sha256
        if (fingerprints is None) != (self.training_median_db is None) or (
            fingerprints is not None
            and (
                len(fingerprints) > len(self.group_ids) + 1
                or any(
                    len(k) != 64 or any(ch not in "0123456789abcdef" for ch in k)
                    for k in fingerprints
                )
            )
        ):
            raise ValueError("invalid calibration observation record")
        if not self.source_id.strip() or not all(x.strip() for x in self.group_ids):
            raise ValueError("calibration requires a source and acquisition groups")
        if self.sensitivity != 1 and (not self.site_sha256 or not self.command_family):
            raise ValueError("a fitted dB sensitivity requires a site and command family")
        if (
            sum(
                (
                    self.sensitivity != 1,
                    self.pointing_db_per_deg2 != 0,
                    self.background_db is not None,
                )
            )
            > 1
        ):
            raise ValueError("only one correction per model")
        if (self.min_signal_db is None) != (self.max_signal_db is None) or (
            self.min_signal_db is not None and self.min_signal_db > self.max_signal_db
        ):
            raise ValueError("invalid signal support")
        return self

    def correct(self, h, angle_sq_deg2):
        level = magnitude_db(h, allow_null=True) + self.nominal_gain_db
        angle = np.asarray(angle_sq_deg2, float)
        if angle.shape != level.shape or not np.isfinite(angle).all() or np.any(angle < 0):
            raise ValueError("invalid angle vector")
        return _power_sum(
            (self.sensitivity * level if self.sensitivity else np.zeros_like(level))
            + self.bias_db
            - self.pointing_db_per_deg2 * angle,
            self.background_db,
        )

    def predict(self, c, track, aim_m, *, command_family=None):
        check_flight_config(c)
        if instrument_key(c) != self.instrument_sha256:
            raise ValueError("frequency, panel or antenna mismatch with fitted instrument")
        h, angle = link_observables(c, track, aim_m)
        if self.site_sha256 and self.site_sha256 != site_key(c, aim_m):
            raise ValueError("profile requires the same site and pointing geometry")
        family = self.command_family if command_family is None else command_family
        if family not in (None, "programmed", "passive_zero"):
            raise ValueError("unknown command family")
        if family == "passive_zero" and np.any(track.states):
            raise ValueError("passive_zero requires all zero states")
        if self.command_family and self.command_family != family:
            raise ValueError("profile requires the same command family")
        level = magnitude_db(h, allow_null=True) + self.nominal_gain_db
        beyond = (angle > self.max_angle_sq_deg2) | ~np.isfinite(level)
        if self.min_signal_db is not None:
            beyond |= level < self.min_signal_db
        if self.max_signal_db is not None:
            beyond |= level > self.max_signal_db
        return dict(
            channel=h,
            angle_sq_deg2=angle,
            raw_db=level,
            s21_db=self.correct(h, angle),
            extrapolated=beyond,
        )

    def evaluate(self, c, track, aim_m, observed_db, *, group, command_family=None):
        """Return the unchanged prediction and a separate held-out S21 report."""
        if self.observation_sha256 is None or self.training_median_db is None:
            raise ValueError("refit the legacy link profile before held-out evaluation")
        if not isinstance(group, str) or not group.strip() or group.strip() in self.group_ids:
            raise ValueError("a new measurement group is required")
        prediction = self.predict(c, track, aim_m, command_family=command_family)
        y = np.asarray(observed_db)
        if (
            y.shape != prediction["raw_db"].shape
            or y.dtype.kind not in "fiu"
            or not np.isfinite(y).all()
        ):
            raise ValueError("one finite real S21 observation per track frame required")
        y = y.astype(float)
        fingerprint = _signal_hash(y)
        if fingerprint in self.observation_sha256:
            raise ValueError("reused calibration observations under another group")
        return prediction, dict(
            group=group.strip(),
            observation_sha256=fingerprint,
            nominal=_error_scores(prediction["raw_db"], y),
            training_median=_error_scores(self.training_median_db, y),
            corrected=_error_scores(prediction["s21_db"], y),
            extrapolated=int(np.sum(prediction["extrapolated"])),
            physical_validation="unvalidated",
            scope="S21 dB, prediction minus observation. Exact duplicates of fitting groups are rejected. The acquisition split requires independent review.",
        )


def fit_link(
    c,
    h,
    angle_sq_deg2,
    observed_db,
    groups,
    *,
    nominal_gain_db,
    source_id,
    pointing=False,
    background=False,
    affine=False,
    site_aim_m=None,
    command_family=None,
):
    """Fit only the supplied training groups. Held-out samples are evaluated by predict()."""
    check_flight_config(c)
    if site_aim_m is not None:
        aim = np.asarray(site_aim_m, float)
        if aim.shape != (3,) or not np.isfinite(aim).all():
            raise ValueError("invalid aim for site calibration")
    if isinstance(groups, (str, bytes)):
        raise ValueError("expected group IDs, one per frame")
    raw = magnitude_db(h) + nominal_gain_db
    angle = np.asarray(angle_sq_deg2, float)
    labels = np.asarray(observed_db)
    if labels.dtype.kind not in "fiu":
        raise ValueError("observed_db must be real S21 readings")
    measured = labels.astype(float)
    if (
        raw.ndim != 1
        or not raw.size
        or angle.shape != raw.shape
        or measured.shape != raw.shape
        or not np.isfinite(angle).all()
        or not np.isfinite(measured).all()
        or (angle < 0).any()
        or len(groups) != len(raw)
        or not all(isinstance(x, str) and x.strip() for x in groups)
    ):
        raise ValueError("expected aligned measurements with group IDs")
    groups = [g.strip() for g in groups]
    residual = measured - raw
    bias = float(np.median(residual))
    slope = 0.0
    floor = None
    sensitivity = 1.0
    if sum(map(bool, (background, pointing, affine))) > 1:
        raise ValueError("fit one correction at a time")
    if not np.isfinite(raw).all():
        raise ValueError("invalid gain")
    if affine:
        if len(raw) < 3 or np.ptp(raw) < 1e-6 or site_aim_m is None or command_family is None:
            raise ValueError(
                "affine fit requires a site, command family and at least three observations at different levels"
            )
        # Learn how far the measured dB excursions follow the model. Never invert a fade.
        fit = least_squares(
            lambda x: x[0] + x[1] * raw - measured,
            [bias, 1.0],
            bounds=([-np.inf, 0.0], [np.inf, 1.0]),
            loss="soft_l1",
            f_scale=1.0,
        )
        if not fit.success:
            raise ValueError("signal calibration did not converge")
        bias, sensitivity = fit.x.tolist()
    if background:
        if np.ptp(raw) < 1e-6:
            raise ValueError("background cannot be identified at one signal level")
        # This is an effective residual power after time gating, not an extra coherent path.
        fit = least_squares(
            lambda x: _power_sum(raw + x[0], x[1]) - measured,
            [bias, np.clip(np.percentile(measured, 10) - 3, -295.0, -1.0)],
            bounds=([-np.inf, -300], [np.inf, 0]),
            loss="soft_l1",
            f_scale=1.0,
        )
        if not fit.success:
            raise ValueError("background fit did not converge")
        bias, floor = fit.x.tolist()
    if pointing:
        if np.ptp(angle) < 1e-7:
            raise ValueError("pointing loss cannot be identified at a single angle")
        # Equivalent symmetric horn HPBW >=10 degrees. Robust to occasional deep nulls.
        fit = least_squares(
            lambda x: x[0] - x[1] * angle - residual,
            [bias, 0.01],
            bounds=([-np.inf, 0], [np.inf, 0.12]),
            loss="soft_l1",
            f_scale=1.0,
        )
        if not fit.success:
            raise ValueError("pointing fit did not converge")
        bias, slope = fit.x.tolist()
    return LinkCalibration(
        instrument_sha256=instrument_key(c),
        source_id=source_id,
        group_ids=sorted(set(groups)),
        observation_sha256=_training_hashes(measured, groups),
        training_median_db=float(np.median(measured)),
        nominal_gain_db=nominal_gain_db,
        bias_db=bias,
        background_db=floor,
        sensitivity=sensitivity,
        site_sha256=None if site_aim_m is None else site_key(c, site_aim_m),
        command_family=command_family,
        min_signal_db=float(raw.min()),
        max_signal_db=float(raw.max()),
        pointing_db_per_deg2=slope,
        max_angle_sq_deg2=float(angle.max()),
    )
