"""Power residuals at one carrier. No phase, delay or material edits.

A fit is conditional on the stated campaign. Receiver rows at the same site
must stay together across partitions and share one interval calibration score.
The module never grants hardware validation status.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_serializer, model_validator
from scipy.optimize import nnls

from .base import Strict
from .bundle import canonical, digest, read
from .city_calibration import CityReference

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")]
SHA = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0, le=100000)]
Level = Annotated[float, Field(ge=-2000, le=2000)]
Frequency = Annotated[float, Field(gt=0, le=1e13)]


class JointReference(Strict, frozen=True):
    request_sha256: SHA
    data_sha256: SHA
    carrier_hz: Frequency
    offset_hz: float
    tx: Count
    rx: Count
    tx_port: Count
    rx_port: Count
    power_basis: Literal["full_power", "per_stream"] = "full_power"


class Campaign(Strict, frozen=True):
    name: Name
    source: Literal["synthetic", "measured"]
    frequency_hz: Frequency
    joint: JointReference | None = None
    city: CityReference | None = None

    @model_serializer(mode="wrap")
    def export(self, handler):
        data = handler(self)
        if self.city is None:
            data.pop("city", None)
        return data

    @model_validator(mode="after")
    def check_frequency(self):
        if self.city and (
            self.joint or self.frequency_hz != self.city.carrier_hz + self.city.offset_hz
        ):
            raise ValueError("ambiguous source or city frequency mismatch")
        if self.joint and self.frequency_hz != self.joint.carrier_hz + self.joint.offset_hz:
            raise ValueError("joint frequency mismatch")
        return self


class PowerRow(Strict, frozen=True):
    sample_id: Name
    environment: Name
    site_id: Name
    regime: Name = "default"
    distance_m: float = Field(gt=0, le=1e9)
    nominal_dbm: Level
    counts: dict[Name, Count] = Field(default_factory=dict, max_length=32)
    measured_dbm: Level | None = None
    time_s: float | None = None
    receiver_m: list[float] | None = Field(default=None, min_length=3, max_length=3)

    @model_serializer(mode="wrap")
    def export(self, handler):
        data = handler(self)
        if self.receiver_m is None:
            data.pop("receiver_m", None)
        return data

    @property
    def site(self):
        return self.environment, self.site_id


class Survey(Strict, frozen=True):
    schema_id: Literal["deeptelecom-power-survey-v1"] = "deeptelecom-power-survey-v1"
    campaign: Campaign
    rows: list[PowerRow] = Field(min_length=1, max_length=100000)

    @model_validator(mode="after")
    def check(self):
        if len({r.sample_id for r in self.rows}) != len(self.rows):
            raise ValueError("duplicate sample ID")
        keys = self.rows[0].counts.keys()
        if any(r.counts.keys() != keys for r in self.rows):
            raise ValueError("inconsistent obstruction columns")
        if len({r.measured_dbm is None for r in self.rows}) > 1:
            raise ValueError("partially missing measurements")
        if any((self.campaign.city is None) != (r.receiver_m is None) for r in self.rows):
            raise ValueError("city measurements require verified receiver coordinates")
        if self.campaign.city and keys:
            raise ValueError("city rays do not accept extra obstacle corrections")
        if self.campaign.joint and (keys or any(r.time_s is None for r in self.rows)):
            raise ValueError("joint traces require timestamps and no extra obstacle correction")
        return self

    def without_labels(self):
        return Survey(
            campaign=self.campaign,
            rows=[r.model_copy(update={"measured_dbm": None}) for r in self.rows],
        )

    def checked(self, *, measured):
        s = Survey.model_validate(self.model_dump())
        if measured and s.rows[0].measured_dbm is None:
            raise ValueError("measured dBm values required")
        if not measured and s.rows[0].measured_dbm is not None:
            raise ValueError("remove labels before prediction")
        return s


def _content_digest(record):
    """Keep the original full-power campaign IDs while separating actual streams."""
    data = record.model_dump()
    ref = data["campaign"]["joint"]
    if ref is not None and ref["power_basis"] == "full_power":
        # This basis was implicit in the initial survey format. New JSON always
        # writes the field. Only its canonical content ID uses the legacy default.
        ref.pop("power_basis")
    return digest(canonical(data))


def _markers(survey):
    # Bind identifiers even if heights or file encodings change.
    samples = {digest(canonical(["sample", r.sample_id])) for r in survey.rows}
    sites = {digest(canonical(["site", *r.site])) for r in survey.rows}
    return samples | sites


def _bounds(values):
    return [min(values), max(values)]


class Support(Strict, frozen=True):
    environments: list[Name] = Field(min_length=1)
    distance_m: list[float] = Field(min_length=2, max_length=2)
    nominal_dbm: list[Level] = Field(min_length=2, max_length=2)
    counts: dict[Name, list[Count]]

    @model_validator(mode="after")
    def check(self):
        if self.distance_m[0] <= 0 or any(
            len(r) != 2 or r[0] > r[1]
            for r in [self.distance_m, self.nominal_dbm, *self.counts.values()]
        ):
            raise ValueError("invalid support interval")
        return self

    @classmethod
    def from_survey(cls, survey):
        rows = survey.rows
        return cls(
            environments=sorted({r.environment for r in rows}),
            distance_m=_bounds([r.distance_m for r in rows]),
            nominal_dbm=_bounds([r.nominal_dbm for r in rows]),
            counts={k: _bounds([r.counts[k] for r in rows]) for k in sorted(rows[0].counts)},
        )

    def outside(self, row):
        reasons = []
        if row.environment not in self.environments:
            reasons.append("environment")
        if not self.distance_m[0] <= row.distance_m <= self.distance_m[1]:
            reasons.append("distance_m")
        if not self.nominal_dbm[0] <= row.nominal_dbm <= self.nominal_dbm[1]:
            reasons.append("nominal_dbm")
        if row.counts.keys() != self.counts.keys():
            raise ValueError("wrong obstruction columns")
        for key, (lo, hi) in self.counts.items():
            if not lo <= row.counts[key] <= hi:
                reasons.append(f"count.{key}")
        return reasons


def _interval_rank(sites, coverage):
    # Read the requested decimal exactly. Binary ceil(25 * 0.56) gives 15 instead of 14.
    return math.ceil((sites + 1) * Fraction(str(coverage)))


def metrics(errors):
    e = np.asarray(errors, float)
    if not len(e):
        return None
    return dict(
        rows=len(e),
        mae_db=float(abs(e).mean()),
        rmse_db=float(np.mean(e**2) ** 0.5),
        mean_error_db=float(e.mean()),
        p90_absolute_error_db=float(np.quantile(abs(e), 0.9)),
    )


class PowerCalibration(Strict, frozen=True):
    """The residual correction subtracts estimated losses from nominal received power."""

    schema_id: Literal["deeptelecom-power-fit-v1"] = "deeptelecom-power-fit-v1"
    physical_validation: Literal["unvalidated"] = "unvalidated"
    campaign: Campaign
    support: Support
    bias_db: dict[Name, float] = Field(min_length=1, max_length=64)
    loss_per_crossing_db: dict[Name, Annotated[float, Field(ge=0)]]
    training_rows: int = Field(ge=1)
    training_sha256: SHA
    seen: list[SHA] = Field(min_length=1)
    coverage: float = Field(gt=0, lt=1)
    interval_radius_db: float | None = Field(default=None, ge=0)
    interval_sites: int = Field(default=0, ge=0)
    excluded_interval_sites: int = Field(default=0, ge=0)
    interval_sha256: SHA | None = None

    @model_validator(mode="after")
    def validate_fit(self):
        if self.loss_per_crossing_db.keys() != self.support.counts.keys():
            raise ValueError("calibration feature mismatch")
        if any(
            self.loss_per_crossing_db[k] and hi == 0 for k, (_, hi) in self.support.counts.items()
        ):
            raise ValueError("unsupported nonzero attenuation")
        if self.interval_sites:
            if (
                self.interval_sha256 is None
                or self.interval_radius_db is None
                or _interval_rank(self.interval_sites, self.coverage) > self.interval_sites
            ):
                raise ValueError("invalid interval calibration")
        elif (
            self.interval_sha256
            or self.interval_radius_db is not None
            or self.excluded_interval_sites
        ):
            raise ValueError("unexpected interval without reserved sites")
        if len(set(self.seen)) != len(self.seen) or len(self.seen) <= self.training_rows:
            raise ValueError("invalid partition audit")
        return self

    def _compute(self, s, *, held, diagnostic):
        if self.campaign != s.campaign:
            raise ValueError("campaign, source, frequency or link mismatch")
        if held and _markers(s).intersection(self.seen):
            raise ValueError("sample or site overlap")
        out = []
        for r in s.rows:
            if r.regime not in self.bias_db:
                raise ValueError("unknown antenna regime")
            reasons = self.support.outside(r)
            if reasons and not diagnostic:
                raise ValueError(f"{r.sample_id} outside training support: {reasons}")
            loss = self.bias_db[r.regime] + sum(
                self.loss_per_crossing_db[k] * r.counts[k] for k in sorted(r.counts)
            )
            power = r.nominal_dbm - loss
            if not math.isfinite(power):
                raise ValueError("invalid corrected power")
            radius = self.interval_radius_db if not reasons else None
            out.append(
                dict(
                    sample_id=r.sample_id,
                    corrected_dbm=power,
                    nominal_dbm=r.nominal_dbm,
                    outside=reasons,
                    lower_dbm=None if radius is None else power - radius,
                    upper_dbm=None if radius is None else power + radius,
                )
            )
        return out

    def _forecast(self, survey, *, held, joint=None, city=None, weather=None, diagnostic=False):
        profile = PowerCalibration.model_validate(self.model_dump())
        s = survey.checked(measured=held)
        _verify_link(joint, profile.campaign, (s,), city=city, weather=weather)
        rows = profile._compute(s, held=held, diagnostic=diagnostic)
        valid = [not r["outside"] for r in rows]
        report = dict(
            physical_validation="unvalidated",
            source=s.campaign.source,
            profile_sha256=_content_digest(profile),
            input_sha256=_content_digest(s),
            supported_rows=sum(valid),
            rows=len(rows),
            predictions=rows,
            outside_counts=dict(Counter(k for r in rows for k in r["outside"])),
        )
        if held:
            errors = np.array(
                [p["corrected_dbm"] - r.measured_dbm for p, r in zip(rows, s.rows, strict=True)]
            )
            report.update(
                metrics=metrics(errors),
                supported_metrics=metrics(errors[valid]),
                nominal=metrics([r.nominal_dbm - r.measured_dbm for r in s.rows]),
                interval=None,
            )
            if profile.interval_radius_db is not None:
                scores, excluded = _group_errors(rows, s)
                # The same site set governs row bounds, coverage counts and denominators.
                use = [r.site in scores for r in s.rows]
                for eligible, row in zip(use, rows, strict=True):
                    if not eligible:
                        row["lower_dbm"] = row["upper_dbm"] = None
                covered = sum(v <= profile.interval_radius_db for v in scores.values())
                report["interval"] = dict(
                    target=profile.coverage,
                    radius_db=profile.interval_radius_db,
                    covered_rows=int(np.sum(abs(errors[use]) <= profile.interval_radius_db)),
                    supported_rows=sum(use),
                    sites=len(scores),
                    covered_sites=covered,
                    excluded_sites=excluded,
                    site_coverage=covered / len(scores) if scores else None,
                )
        return report

    def predict(self, query: Survey, *, joint=None, city=None, weather=None):
        return self._forecast(query, held=False, joint=joint, city=city, weather=weather)

    def evaluate(self, holdout: Survey, *, diagnostic=False, joint=None, city=None, weather=None):
        """Only diagnostics may report out-of-support predictions, without intervals."""
        if type(diagnostic) is not bool:
            raise ValueError("diagnostic must be boolean")
        return self._forecast(
            holdout, held=True, diagnostic=diagnostic, joint=joint, city=city, weather=weather
        )


def _group_errors(predictions, survey):
    scores = {}
    excluded = set()
    for p, r in zip(predictions, survey.rows, strict=True):
        if p["outside"]:
            excluded.add(r.site)
        scores[r.site] = max(scores.get(r.site, 0.0), abs(p["corrected_dbm"] - r.measured_dbm))
    return {k: v for k, v in scores.items() if k not in excluded}, len(excluded)


def fit_power(
    train: Survey,
    interval: Survey | None = None,
    *,
    coverage=0.90,
    joint=None,
    city=None,
    weather=None,
) -> PowerCalibration:
    """Fit shared nonnegative obstruction costs after centering within regimes."""
    s = train.checked(measured=True)
    reserved = interval.checked(measured=True) if interval is not None else None
    _verify_link(joint, s.campaign, (s, reserved), city=city, weather=weather)
    rows = s.rows
    names = sorted(rows[0].counts)
    regimes = sorted({r.regime for r in rows})
    if len(regimes) > 64:
        raise ValueError("too many antenna regimes")
    costs = np.zeros(len(names))
    x = np.array([[r.counts[k] for k in names] for r in rows], float)
    y = np.array([r.nominal_dbm - r.measured_dbm for r in rows])
    active = x.any(axis=0)
    centered = x[:, active].copy()
    target = y.copy()
    groups = {}
    for key in regimes:
        mask = np.array([r.regime == key for r in rows])
        groups[key] = mask
        if active.any():
            centered[mask] -= centered[mask].mean(axis=0)
        target[mask] -= target[mask].mean()
    if len(rows) <= len(regimes) + int(active.sum()) or (
        active.any() and np.linalg.matrix_rank(centered) != int(active.sum())
    ):
        raise ValueError("rank deficient or underdetermined residual fit")
    if active.any():
        costs[active] = nnls(centered, target)[0]
    residual = y - x @ costs
    model = PowerCalibration(
        campaign=s.campaign,
        support=Support.from_survey(s),
        bias_db={k: float(residual[v].mean()) for k, v in groups.items()},
        loss_per_crossing_db=dict(zip(names, costs.tolist(), strict=True)),
        training_rows=len(rows),
        training_sha256=_content_digest(s),
        seen=sorted(_markers(s)),
        coverage=coverage,
    )
    if interval is None:
        return model
    pred = model._compute(reserved, held=True, diagnostic=True)
    scores, excluded = _group_errors(pred, reserved)
    rank = _interval_rank(len(scores), model.coverage)
    if rank > len(scores):
        raise ValueError("insufficient supported interval sites for requested coverage")
    return PowerCalibration.model_validate(
        {
            **model.model_dump(),
            "seen": sorted(set(model.seen) | _markers(reserved)),
            "interval_sha256": _content_digest(reserved),
            "interval_sites": len(scores),
            "excluded_interval_sites": excluded,
            "interval_radius_db": sorted(scores.values())[rank - 1],
        }
    )


def verify_power(
    model: PowerCalibration,
    train: Survey,
    interval: Survey | None = None,
    *,
    joint=None,
    city=None,
    weather=None,
):
    """Audit against the original partitions. A matching digest alone is insufficient."""
    replay = fit_power(
        train, interval, coverage=model.coverage, joint=joint, city=city, weather=weather
    )
    if model != replay:
        raise ValueError("profile differs from independent refit")
    return dict(
        internal_consistency="PASS",
        physical_validation="unvalidated",
        training_sha256=model.training_sha256,
        interval_sha256=model.interval_sha256,
    )


def _readings(path, time_s):
    if path is None:
        return dict.fromkeys(range(len(time_s)))
    values = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, []) != ["frame", "time_s", "measured_dbm"]:
            raise ValueError("expected frame,time_s,measured_dbm")
        for row in rows:
            if len(row) != 3:
                raise ValueError("malformed observation row")
            index = int(row[0])
            if index in values or not 0 <= index < len(time_s):
                raise ValueError("duplicate or out-of-range frame")
            if float(row[1]) != time_s[index]:
                raise ValueError("frame timestamp does not match verified time axis")
            values[index] = float(row[2])
    if not values:
        raise ValueError("empty observation file")
    return values


def _joint_rows(data, reference, indices):
    def select(axis, value):
        matches = np.flatnonzero(np.asarray(data[axis]) == value)
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous {axis}")
        return int(matches[0])

    i = select("carrier_hz", reference.carrier_hz)
    j = select("offsets_hz", reference.offset_hz)
    power = data["coherent_power_dbm"]
    axes = reference.rx, reference.rx_port, reference.tx, reference.tx_port
    if power.ndim != 7 or any(
        index >= size for index, size in zip(axes, power.shape[2:6], strict=True)
    ):
        raise ValueError("invalid link or port")
    chosen = power[(i, slice(None), *axes, j)]
    if reference.power_basis == "per_stream":
        # _grid splits a single BS budget over Tx ports and tones only. A
        # stream is one of those terms, before any receiver-side summation.
        chosen = chosen - 10.0 * math.log10(power.shape[5] * power.shape[6])
    rows = []
    for frame, reading in sorted(indices.items()):
        tx = data["tx_m"][frame, reference.tx]
        rx = data["rx_m"][frame, reference.rx]
        xyz = np.rint(np.concatenate([tx, rx]) * 1000).astype(np.int64).tolist()
        rows.append(
            PowerRow(
                sample_id=f"frame{frame}",
                environment="joint",
                site_id=digest(canonical(xyz)),
                time_s=float(data["time_s"][frame]),
                distance_m=float(np.linalg.norm(tx - rx)),
                nominal_dbm=float(chosen[frame]),
                measured_dbm=reading,
            )
        )
    return rows


def _verified_joint(path):
    from .joint import load_joint_data

    manifest = path / "joint.json"
    before = read(manifest)
    data = load_joint_data(path)
    if before != read(manifest):
        raise ValueError("joint record changed during verification")
    return before, data


def joint_survey(
    path,
    *,
    campaign,
    source,
    carrier_hz,
    offset_hz=0.0,
    tx=0,
    rx=0,
    tx_port=0,
    rx_port=0,
    power_basis: Literal["full_power", "per_stream"] = "full_power",
    readings=None,
):
    """Align one verified joint-solver carrier, tone and port pair with exact frame labels."""
    report, data = _verified_joint(Path(path))
    reference = JointReference(
        request_sha256=report["request_sha256"],
        data_sha256=report["data_sha256"],
        tx=tx,
        rx=rx,
        tx_port=tx_port,
        rx_port=rx_port,
        power_basis=power_basis,
        carrier_hz=carrier_hz,
        offset_hz=offset_hz,
    )
    try:
        values = _readings(readings, data["time_s"])
    except csv.Error as exc:
        raise ValueError("malformed observations") from exc
    return Survey(
        campaign=Campaign(
            name=campaign,
            source=source,
            frequency_hz=reference.carrier_hz + reference.offset_hz,
            joint=reference,
        ),
        rows=_joint_rows(data, reference, values),
    )


def _verify_link(path, campaign, surveys, *, city=None, weather=None):
    if campaign.city is not None or city is not None or weather is not None:
        from .city_calibration import verify_surveys

        if campaign.city is None or path is not None or city is None:
            raise ValueError("city artifact required only for a city campaign")
        return verify_surveys(city, weather, campaign, surveys)
    if (campaign.joint is None) != (path is None):
        raise ValueError("joint artifact required exactly for a linked profile")
    if path is None:
        return
    path = Path(path)
    report, data = _verified_joint(path)
    reference = campaign.joint
    if (
        reference.request_sha256 != report["request_sha256"]
        or reference.data_sha256 != report["data_sha256"]
    ):
        raise ValueError("joint input or output differs from calibration source")
    for survey in surveys:
        if survey is None:
            continue
        rows = survey.without_labels().rows
        frames = [int(r.sample_id.removeprefix("frame")) for r in rows]
        if any(not 0 <= index < len(data["time_s"]) for index in frames):
            raise ValueError("invalid frame")
        baseline = _joint_rows(data, reference, dict.fromkeys(frames))
        if sorted(rows, key=lambda r: r.time_s) != baseline:
            raise ValueError("joint nominal power or geometry was modified")


def register(sub):
    group = sub.add_parser("calibration", help="fit and audit received-power residuals")
    actions = group.add_subparsers(dest="action", required=True)
    from .city_calibration import add_city_arguments

    add_city_arguments(
        actions.add_parser("city", help="pair Generate city receivers with measured power")
    )
    for action in ("fit", "verify", "predict", "evaluate", "joint"):
        cmd = actions.add_parser(action)
        cmd.add_argument("path", type=Path)
        if action != "verify":
            cmd.add_argument("--out", type=Path, required=True)
        if action in ("fit", "verify"):
            cmd.add_argument(
                "--interval", type=Path, help="disjoint survey for the uncertainty radius"
            )
        if action == "verify":
            cmd.add_argument("--train", type=Path, required=True)
        if action != "joint":
            links = cmd.add_mutually_exclusive_group()
            links.add_argument(
                "--joint", type=Path, help="original joint result for linked profiles"
            )
            links.add_argument("--city", type=Path, help="verified original Generate result")
            cmd.add_argument("--weather", type=Path, help="original city analysis directory")
        if action == "fit":
            cmd.add_argument("--coverage", type=float, default=0.90)
        if action in ("predict", "evaluate"):
            cmd.add_argument("survey", type=Path)
        if action == "evaluate":
            cmd.add_argument(
                "--diagnostic",
                action="store_true",
                help="score flagged unsupported rows without prediction intervals",
            )
        if action == "joint":
            cmd.add_argument("--campaign", required=True)
            cmd.add_argument("--source", choices=("measured", "synthetic"), required=True)
            cmd.add_argument("--carrier-hz", required=True, type=float)
            cmd.add_argument("--offset-hz", type=float, default=0.0)
            cmd.add_argument(
                "--power-basis",
                choices=("full_power", "per_stream"),
                default="full_power",
                help="full BS power on this coefficient (default) or one transmitted port/tone component",
            )
            for axis in ("tx", "rx", "tx-port", "rx-port"):
                cmd.add_argument("--" + axis, type=int, default=0)
            cmd.add_argument("--readings", type=Path, help="CSV with frame,time_s,measured_dbm")


def run(args):
    def survey(path):
        return Survey.model_validate(read(path))

    if args.action == "city":
        from .city_calibration import import_city

        return import_city(args)
    links = (
        {}
        if args.action == "joint"
        else dict(joint=args.joint, city=args.city, weather=args.weather)
    )
    if args.action == "joint":
        table = joint_survey(
            args.path,
            campaign=args.campaign,
            source=args.source,
            carrier_hz=args.carrier_hz,
            offset_hz=args.offset_hz,
            tx=args.tx,
            rx=args.rx,
            tx_port=args.tx_port,
            rx_port=args.rx_port,
            power_basis=args.power_basis,
            readings=args.readings,
        )
        payload = table.model_dump()
        report = dict(
            campaign=table.campaign.model_dump(),
            rows=len(table.rows),
            labels=args.readings is not None,
        )
    elif args.action in ("fit", "verify"):
        reserved = survey(args.interval) if args.interval else None
        if args.action == "verify":
            return verify_power(
                PowerCalibration.model_validate(read(args.path)),
                survey(args.train),
                reserved,
                **links,
            )
        model = fit_power(survey(args.path), reserved, coverage=args.coverage, **links)
        payload = model.model_dump()
        report = model.model_dump(exclude={"seen"})
    else:
        model = PowerCalibration.model_validate(read(args.path))
        query = survey(args.survey)
        if args.action == "evaluate":
            payload = model.evaluate(query, diagnostic=args.diagnostic, **links)
        elif args.action == "predict":
            payload = model.predict(query, **links)
        else:
            raise ValueError("unknown calibration action")
        report = {k: v for k, v in payload.items() if k != "predictions"}
    raw = canonical(payload) + b"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(raw)
    return dict(**report, output_sha256=digest(raw))
