"""Cross-validated complex ridge for a fixed physical link and a binary panel.

The intercept absorbs the fixed background and switch midpoint. Shrink only the
switch differences. Repeat frames must be coherently averaged before import.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bundle import canonical, digest, hash_file
from .ris_csi import (
    _AXES,
    _STATS,
    CSIProfile,
    CSISweep,
    _array,
    _codes,
    _design,
    _read,
    _signature,
    csi_metrics,
    fit_csi,
)

PENALTIES = (0.0, 0.01, 0.1, 1.0)
FOLDS = 4
_SCHEMA = "deeptelecom-ris-estimator-v2"


def _fit_chunks(x, y, penalties):
    """One centered real SVD serves all tones and penalties in a fold."""
    if len(x) < x.shape[1]:
        raise ValueError("too few distinct commands for a full-rank training fold")
    try:
        s = np.linalg.svd(x, compute_uv=False)
        if s[0] > 1e6 * s[-1]:
            raise ValueError("rank deficient or ill-conditioned design")
        z = x[:, 1:]
        center = z.mean(axis=0)
        background = y.mean(axis=0)
        u, d, vh = np.linalg.svd(z - center, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("unstable binary design") from exc
    projected = u.T @ (y - background)
    for penalty in penalties:
        shrink = d / (d * d + len(x) * penalty)
        g = vh.T @ (shrink[:, None] * projected)
        w = np.vstack((background - center @ g, g))
        if not np.isfinite(w).all():
            raise ValueError("nonfinite CSI weights")
        yield w, float(s[0] / s[-1])


def _strength(csi):
    """Relative dB with equal per-tone weights, without squaring large CSI values."""
    peak = np.max(np.abs(csi), axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("invalid CSI magnitude")
    valid = peak > 0
    db = np.full(len(csi), -np.inf)
    normalized = np.abs(csi[valid]) / peak[valid, None]
    db[valid] = 20 * np.log10(peak[valid]) + 10 * np.log10(np.mean(normalized**2, axis=1))
    return db


def _selection(truth, estimate, book_size):
    k = len(truth)
    n = k if book_size is None else book_size
    if type(n) is not int or n < 1 or k % n:
        raise ValueError("book size must divide the held-out command count")
    actual = truth.reshape(-1, n)
    choices = estimate.reshape(-1, n).argmax(axis=1)
    chosen = actual[np.arange(len(actual)), choices]
    valid = np.isfinite(chosen)
    # A zero-power winner has no finite logarithmic regret. Keep the book
    # visible and suppress the overall mean, rather than silently dropping it.
    regret = np.full(len(actual), np.inf)
    regret[valid] = actual[valid].max(axis=1) - chosen[valid]
    best = int(estimate.argmax())
    return dict(
        book_size=n,
        books=len(actual),
        regret_db=[float(v) if np.isfinite(v) else None for v in regret],
        mean_regret_db=float(regret.mean()) if valid.all() else None,
        exact_winners=int(np.sum(regret == 0)),
        within_1db=int(np.sum(regret <= 1)),
        whole_book_selected_index=best,
        whole_book_regret_db=float(truth.max() - truth[best]) if np.isfinite(truth[best]) else None,
    )


def _score(actual, predicted, size):
    if not np.isfinite(actual).all():
        raise ValueError("finite CSI required")
    metrics = csi_metrics(actual, predicted)
    metrics["complex_nmse"] = metrics["complex_nrmse"] ** 2
    truth = _strength(actual)
    metrics["selection"] = _selection(truth, _strength(predicted), size)
    return metrics


def _row_signatures(csi):
    # Exact full-row identity is evidence of possible cross-partition copying.
    # Independent all-zero rows can occur at disconnected receivers.
    return tuple(_signature(row) if np.any(row) else "" for row in csi)


def _digest(training, observations):
    return digest(
        canonical(
            [
                training.link_id,
                training.center_hz,
                training.tone_id.tolist(),
                list(training.states.shape),
                digest(training.states.tobytes()),
                observations,
            ]
        )
    )


@dataclass(frozen=True, eq=False)
class CSIEstimator:
    """Regularized coefficients and training-only fold errors in grid order."""

    profile: CSIProfile
    # Squared error and observation energy summed over all commands and tones
    # in the validation fold, after one common scaling for numerical safety.
    fold_sse: np.ndarray
    fold_energy: np.ndarray
    training_row_sha256: tuple[str, ...]

    def __post_init__(self):
        for key, shape in (("fold_sse", (FOLDS, len(PENALTIES))), ("fold_energy", (FOLDS,))):
            value = _array(getattr(self, key), "f", np.float64)
            if value.shape != shape or np.any(value < 0):
                raise ValueError("invalid cross-validation statistics")
            object.__setattr__(self, key, value)
        tr = self.profile.training
        keys = tuple(self.training_row_sha256)
        if (
            len(keys) != len(tr.states)
            or not any(keys)
            or any(
                not isinstance(v, str) or (v and not re.fullmatch("[0-9a-f]{64}", v)) for v in keys
            )
        ):
            raise ValueError("invalid training row signatures")
        object.__setattr__(self, "training_row_sha256", keys)
        if len(tr.states) - math.ceil(len(tr.states) / FOLDS) < tr.states[0].size + 1:
            raise ValueError("too few commands for cross-validation")
        if np.any(self.fold_energy <= 0) or not np.isfinite(self.cv_nmse).all():
            raise ValueError("invalid fold energy or errors")

    @property
    def cv_nmse(self):
        return self.fold_sse.sum(axis=0) / self.fold_energy.sum()

    @property
    def penalty(self):
        return PENALTIES[int(np.argmin(self.cv_nmse))]

    def summary(self):
        tr = self.profile.training
        return dict(
            schema_id=_SCHEMA,
            physical_validation="unvalidated",
            link_id=tr.link_id,
            center_hz=tr.center_hz,
            tones=len(tr.tone_id),
            panel_shape=list(tr.states.shape[1:]),
            commands=len(tr.states),
            condition=self.profile.condition,
            training_sha256=_digest(tr, self.profile.observations_sha256),
            penalties=list(PENALTIES),
            penalty=self.penalty,
            cv_nmse=self.cv_nmse.tolist(),
            validation_rows=[
                len(chunk) for chunk in np.array_split(np.arange(len(tr.states)), FOLDS)
            ],
            fold_nmse=(self.fold_sse / self.fold_energy[:, None]).tolist(),
        )

    def _checksum(self):
        p = self.profile
        return digest(
            canonical(
                [
                    self.summary(),
                    _signature(p.weights),
                    _signature(p.mean_csi),
                    self.fold_sse.tolist(),
                    self.fold_energy.tolist(),
                    self.training_row_sha256,
                ]
            )
        )

    def save(self, path):
        p = self.profile
        with Path(path).open("xb") as f:
            np.savez(
                f,
                **p.training.axes(),
                **{k: getattr(p, k) for k in _STATS},
                schema_id=_SCHEMA,
                fold_sse=self.fold_sse,
                fold_energy=self.fold_energy,
                training_row_sha256=np.asarray(self.training_row_sha256, dtype="<U64"),
                checksum=self._checksum(),
            )

    @classmethod
    def load(cls, path):
        data = _read(
            path,
            (
                *_AXES,
                *_STATS,
                "schema_id",
                "fold_sse",
                "fold_energy",
                "training_row_sha256",
                "checksum",
            ),
        )
        if data["schema_id"] != _SCHEMA:
            raise ValueError("wrong estimator schema")
        book = CSISweep(**{k: data[k] for k in _AXES})
        profile = CSIProfile(book, **{k: data[k] for k in _STATS})
        model = cls(
            profile, data["fold_sse"], data["fold_energy"], data["training_row_sha256"].tolist()
        )
        if model._checksum() != data["checksum"]:
            raise ValueError("estimator checksum mismatch")
        return model

    def predict(self, book: CSISweep):
        if book.csi is not None:
            raise ValueError("prediction requires unlabelled commands")
        if _codes(self.profile.training.states) & _codes(book.states):
            raise ValueError("training commands reused")
        return self.profile.predict(book)

    def evaluate(self, held: CSISweep, *, book_size=None):
        if held.csi is None:
            raise ValueError("held-out measurements required")
        seen = set(self.training_row_sha256) - {""}
        if seen.intersection(
            _row_signatures(held.csi)
        ) or self.profile.observations_sha256 == _signature(held.csi):
            raise ValueError("training observations reused")
        prediction = self.predict(CSISweep(**held.axes()))
        return dict(
            physical_validation="unvalidated",
            commands=len(held.states),
            observations_sha256=_digest(held, _signature(held.csi)),
            model=_score(held.csi, prediction, book_size),
        )


def fit_estimator(train: CSISweep) -> CSIEstimator:
    """Use four contiguous, command-disjoint folds. No held-out labels are accepted."""
    y = train.csi
    if y is None or not np.any(y != y[:1]):
        raise ValueError("measured command contrast required")
    x = _design(train.states)
    scale = float(np.max(abs(y)))
    if not 0 < scale < np.inf:
        raise ValueError("invalid CSI scale")
    target = y / scale
    error = np.empty((FOLDS, len(PENALTIES)))
    energy = np.empty(FOLDS)
    for i, valid in enumerate(np.array_split(np.arange(len(y)), FOLDS)):
        keep = np.ones(len(y), bool)
        keep[valid] = False
        energy[i] = np.sum(abs(target[valid]) ** 2)
        if not energy[i] > 0:
            raise ValueError("nonzero power required for every validation fold")
        for j, (w, _) in enumerate(_fit_chunks(x[keep], target[keep], PENALTIES)):
            error[i, j] = np.sum(abs(x[valid] @ w - target[valid]) ** 2)
    penalty = PENALTIES[int(np.argmin(error.sum(axis=0) / energy.sum()))]
    weights, condition = next(_fit_chunks(x, target, [penalty]))
    profile = CSIProfile(
        CSISweep(**train.axes()), weights * scale, target.mean(0) * scale, condition, _signature(y)
    )
    return CSIEstimator(profile, error, energy, _row_signatures(y))


def verify_estimator(model: CSIEstimator, train: CSISweep):
    """Refit every training fold, including the penalty choice."""
    replay = fit_estimator(train)
    if (
        model.summary()["training_sha256"] != replay.summary()["training_sha256"]
        or model.penalty != replay.penalty
        or model.training_row_sha256 != replay.training_row_sha256
    ):
        raise ValueError("training or selected penalty mismatch")
    for a, b in (
        (model.fold_sse, replay.fold_sse),
        (model.fold_energy, replay.fold_energy),
        (model.profile.weights, replay.profile.weights),
        (model.profile.mean_csi, replay.profile.mean_csi),
        (model.profile.condition, replay.profile.condition),
    ):
        if not np.allclose(a, b, rtol=1e-9, atol=1e-12 * np.max(abs(np.asarray(b)))):
            raise ValueError("estimator differs from training refit")
    return dict(
        internal_consistency="PASS", physical_validation="unvalidated", penalty=model.penalty
    )


def compare_estimators(model: CSIEstimator, train: CSISweep, held: CSISweep, *, book_size=None):
    """Paired historical OLS and constant baselines on the exact training budget."""
    verify_estimator(model, train)
    result = model.evaluate(held, book_size=book_size)
    ols = fit_csi(train)
    result["ols"] = _score(held.csi, ols.predict(held), book_size)
    constant = np.broadcast_to(ols.mean_csi, held.csi.shape)
    mean = csi_metrics(held.csi, constant)
    db = _strength(train.csi)
    truth = _strength(held.csi)
    median = float(np.median(db[np.isfinite(db)]))
    delta = truth[np.isfinite(truth)] - median
    result["constant"] = dict(
        complex_nmse=mean["complex_nrmse"] ** 2,
        complex_nrmse=mean["complex_nrmse"],
        valid_power_rows=len(delta),
        band_power_mae_db=float(np.mean(abs(delta))),
        band_power_rmse_db=float(np.mean(delta**2) ** 0.5),
        selection=_selection(truth, np.full_like(truth, median), book_size),
    )
    return result


def register(sub):
    group = sub.add_parser("estimation", help="fixed-link binary RIS channel estimation")
    actions = group.add_subparsers(dest="action", required=True)
    for action in ("fit", "predict", "evaluate", "verify"):
        p = actions.add_parser(action)
        if action == "fit":
            p.add_argument("training", type=Path)
        else:
            p.add_argument("profile", type=Path)
        if action in ("fit", "predict", "evaluate"):
            p.add_argument("--out", type=Path, required=True)
        if action == "predict":
            p.add_argument("commands", type=Path, help="unlabelled CSISweep NPZ")
        if action == "evaluate":
            p.add_argument("held", type=Path)
            p.add_argument("--book-size", type=int, help="contiguous group size, default all")
        if action in ("evaluate", "verify"):
            p.add_argument(
                "--train",
                type=Path,
                required=action == "verify",
                help="original survey for refitting and paired baselines",
            )


def run(args):
    if args.action == "verify":
        return verify_estimator(CSIEstimator.load(args.profile), CSISweep.load(args.train))
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        model = fit_estimator(CSISweep.load(args.training))
        model.save(path)
        summary = model.summary()
    elif args.action == "predict":
        model = CSIEstimator.load(args.profile)
        book = CSISweep.load(args.commands, measured=False)
        signal = model.predict(book)
        winner = int(_strength(signal).argmax())
        with path.open("xb") as f:
            np.savez(
                f,
                **book.axes(),
                predicted_csi=signal,
                selected_index=winner,
                selected_states=book.states[winner],
                profile_sha256=hash_file(args.profile),
            )
        summary = dict(
            selected_index=winner,
            commands=len(book.states),
            link_id=book.link_id,
            physical_validation="unvalidated",
        )
    elif args.action == "evaluate":
        model = CSIEstimator.load(args.profile)
        held = CSISweep.load(args.held)
        if args.train is not None:
            result = compare_estimators(
                model, CSISweep.load(args.train), held, book_size=args.book_size
            )
        else:
            result = model.evaluate(held, book_size=args.book_size)
        result.update(profile_sha256=hash_file(args.profile), estimator=model.summary())
        with path.open("xb") as f:
            f.write(canonical(result) + b"\n")
        summary = dict(
            complex_nmse=result["model"]["complex_nmse"],
            band_power_mae_db=result["model"]["band_power_mae_db"],
            mean_regret_db=result["model"]["selection"]["mean_regret_db"],
            physical_validation="unvalidated",
        )
    else:
        raise ValueError("unknown estimation action")
    return dict(**summary, output_sha256=hash_file(path))
