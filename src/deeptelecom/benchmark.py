"""Strictly causal echo forecasting, with flight-level splits and independent scoring."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from .base import Strict
from .bundle import hash_file, read, write
from .corpus import PARTS, CorpusPlan, iter_corpus
from .scenes import canonical, digest

HORIZONS = (1, 5)
ORDER = 8
REFERENCE_SHA256 = "a8e9bbc89e7b12f33c312a3feeb2896ebc40c7d23c0a6b39189737e071abf021"
PENALTIES = (1e-8, 1e-4, 1e-2)
METHODS = ("hold", "linear", "phase", "train_ridge", "local_ridge")


class EchoTask(Strict):
    schema_id: Literal["deeptelecom-forecast-v1"] = "deeptelecom-forecast-v1"
    history: int = Field(123, ge=24, le=2043)
    snr_db: float | None = Field(20.0, ge=-10.0, le=100.0)

    include_clean: bool = True

    @model_validator(mode="after")
    def nonempty(self):
        if self.snr_db is None and not self.include_clean:
            raise ValueError("select a clean or noisy observation")
        return self

    def conditions(self):
        if not self.include_clean:
            return [self.snr_db]
        return [None] if self.snr_db is None else [None, self.snr_db]


@dataclass(frozen=True)
class ForecastRows:
    """Only the observed array and the corresponding sampling condition enter test prediction."""

    keys: list[dict]
    observed: np.ndarray
    targets: np.ndarray


def _observed(clean, snr, seed, key):
    """Determine even the noise amplitude exclusively from the history."""
    if snr is None:
        return clean.copy()
    rng = np.random.default_rng([seed, int(key[:16], 16)])
    noise = rng.standard_normal((2, len(clean)))
    scale = np.sqrt(np.mean(abs(clean) ** 2) / (2 * 10 ** (snr / 10)))
    return clean + scale * (noise[0] + 1j * noise[1])


def _windows(sample, task, seed, seen=None):
    step = task.history + max(HORIZONS)
    size = sample.echo.shape[-1]
    if size < step:
        raise ValueError("history and targets exceed this flight")
    # Tail alignment keeps the final observation at index 2042 for a 2048-sample source.
    for k, hz in enumerate(sample.carrier_hz):
        for s, station in enumerate(sample.stations):
            for start in range(size % step, size - step + 1, step):
                stop = start + task.history
                clean = sample.echo[k, s, start:stop].copy()
                if not np.mean(abs(clean) ** 2) > 0:
                    raise ValueError(f"unobservable history {sample.key} {station} {start}")
                if seen is not None:
                    identity = digest(clean.astype("<c16").tobytes())
                    if seen.setdefault(identity, sample.split) != sample.split:
                        raise ValueError("repeated clean history across splits")
                for snr in task.conditions():
                    meta = dict(
                        source=sample.source,
                        split=sample.split,
                        station=station,
                        carrier_hz=float(hz),
                        weather_index=sample.weather_index,
                        start=start,
                        last=stop - 1,
                        snr_db=snr,
                    )
                    key = digest(canonical(meta))
                    x = _observed(clean, snr, seed, key)
                    target = sample.echo[k, s, stop - 1 + np.asarray(HORIZONS)].copy()
                    row_id = digest(canonical(meta) + x.astype("<c16").tobytes())
                    yield {"id": row_id, **meta}, x, target


def forecast_rows(root, task=None, *, expected_sha256=None):
    """Extract non-overlapping windows. Future values and STFTs are never model features."""
    root = Path(root)
    task = EchoTask.model_validate((task or EchoTask()).model_dump())
    plan = CorpusPlan.load(root / "plan.json")
    count = 0
    for job in plan.jobs():
        count += (
            len(job.stations)
            * len(job.frequencies)
            * (job.samples // (task.history + max(HORIZONS)))
        )
    count *= len(task.conditions())
    if count > 65536 or count * task.history > 8_388_608:
        raise ValueError("forecast data exceeds the in-memory budget")
    grouped = {part: [] for part in PARTS}
    seen = {}
    for sample in iter_corpus(root, expected_sha256=expected_sha256):
        for meta, x, y in _windows(sample, task, plan.seed, seen):
            grouped[sample.split].append((meta, x, y))
    result = {}
    for split, lists in grouped.items():
        if not lists:
            raise ValueError("empty forecast split")
        keys, x, y = zip(*lists, strict=True)
        result[split] = ForecastRows(list(keys), np.stack(x), np.stack(y))
    return result


def _scale(x):
    scale = np.sqrt(np.mean(abs(x) ** 2, axis=-1, keepdims=True))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("history needs finite nonzero RMS")
    return scale


def _ridge(x, y, penalty):
    """Direct multistep complex ridge. The penalty is relative to average column energy."""
    trans = x.conj().swapaxes(-2, -1)
    gram = trans @ x
    regularizer = penalty * np.trace(gram, axis1=-2, axis2=-1).real / ORDER
    if np.any(regularizer <= 0) or not np.isfinite(regularizer).all():
        raise ValueError("ridge fit requires finite nonzero lag energy")
    return np.linalg.solve(gram + regularizer[..., None, None] * np.eye(ORDER), trans @ y)


def _select(train, valid):
    # No test targets or test normalizers are accepted here.
    xx, yy = train
    scale = _scale(xx)
    x = xx[:, -ORDER:] / scale
    y = yy / scale
    vx, vy = valid
    fit = np.stack([_ridge(x, y, p) for p in PENALTIES])
    errs = np.sum(abs(vx[None, :, -ORDER:] @ fit - vy[None]) ** 2, axis=1)
    best = np.argmin(errs, axis=0)
    return fit[best, :, np.arange(len(HORIZONS))].T, [PENALTIES[i] for i in best]


def predict(observed, weights):
    """Every local fit uses only one history. No cross-row or future input."""
    x = np.asarray(observed)
    w = np.asarray(weights)
    if (
        x.ndim != 2
        or x.shape[1] < 24
        or not len(x)
        or x.dtype.kind != "c"
        or w.shape != (ORDER, len(HORIZONS))
        or w.dtype.kind != "c"
        or not np.isfinite(w).all()
    ):
        raise ValueError("expected complex histories and trained complex coefficients")
    scale = _scale(x)
    last = x[:, -1:]
    phase = np.angle(np.sum(x[:, 1:] * x[:, :-1].conj(), axis=1, keepdims=True))
    h = np.asarray(HORIZONS)
    local = []
    for start in range(0, len(x), 64):
        part = x[start : start + 64] / scale[start : start + 64]
        z = np.lib.stride_tricks.sliding_window_view(part, ORDER + max(HORIZONS), axis=1)
        beta = _ridge(z[:, :, :ORDER], z[:, :, ORDER - 1 + h], 1e-4)
        local.append((x[start : start + 64, None, -ORDER:] @ beta)[:, 0, :])
    results = dict(
        hold=np.repeat(last, len(h), axis=1),
        linear=last + h * (last - x[:, -2:-1]),
        phase=last * np.exp(1j * h * phase),
        train_ridge=x[:, -ORDER:] @ w,
        local_ridge=np.concatenate(local),
    )
    if any(not np.isfinite(v).all() for v in results.values()):
        raise ValueError("nonfinite forecast")
    return results


def _groups(keys):
    groups = {}
    for i, row in enumerate(keys):
        key = (row["carrier_hz"], row["snr_db"])
        groups.setdefault(key, []).append(i)
    return groups


def _baselines(rows):
    groups = {part: _groups(v.keys) for part, v in rows.items()}
    test = rows["test"]
    predictions = {method: np.empty((len(test.keys), len(HORIZONS)), complex) for method in METHODS}
    audit = []
    for key, indices in groups["test"].items():

        def split(part, key=key):
            i = groups[part][key]
            return rows[part].observed[i], rows[part].targets[i]

        w, penalty = _select(split("train"), split("validation"))
        forecasts = predict(test.observed[indices].copy(), w)
        for method, values in forecasts.items():
            predictions[method][indices] = values
        audit.append(
            dict(
                carrier_hz=key[0],
                snr_db=key[1],
                train_rows=len(groups["train"][key]),
                validation_rows=len(groups["validation"][key]),
                test_rows=len(indices),
                penalty=penalty,
                real=w.real.tolist(),
                imag=w.imag.tolist(),
            )
        )
    return predictions, audit


def _energies(y, pred):
    estimate = np.asarray(pred)
    if y.shape != estimate.shape or estimate.dtype.kind != "c" or not np.isfinite(estimate).all():
        raise ValueError("finite complex predictions must match targets")
    with np.errstate(over="ignore", invalid="ignore"):
        err = abs(estimate - y) ** 2
        power = abs(y) ** 2
    if not (np.isfinite(err).all() and np.isfinite(power).all()):
        raise ValueError("nonfinite energy")
    return err, power


def _metric(err, power):
    total = float(power.sum())
    if not total > 0 or not np.isfinite(total):
        raise ValueError("zero or invalid target energy")
    ratio = float(err.sum()) / total
    if not np.isfinite(ratio):
        raise ValueError("invalid NMSE")
    return dict(nmse=ratio, nmse_db=float(10 * np.log10(ratio)) if ratio > 0 else None)


def metrics(test, pred):
    """Micro energy ratio and equal-flight mean, split by carrier and observation noise."""
    err, power = _energies(test.targets, pred)
    result = []
    for group, idx in _groups(test.keys).items():
        by_flight = {}
        by_weather = {}
        for i in idx:
            by_flight.setdefault(test.keys[i]["source"], []).append(i)
            by_weather.setdefault(test.keys[i]["weather_index"], []).append(i)
        for j, h in enumerate(HORIZONS):

            def score(rows, j=j):
                return _metric(err[rows, j], power[rows, j])

            flight_scores = [score(v)["nmse"] for v in by_flight.values()]
            result.append(
                dict(
                    carrier_hz=group[0],
                    snr_db=group[1],
                    horizon=h,
                    windows=len(idx),
                    flights=len(by_flight),
                    flight_mean_nmse=float(np.mean(flight_scores)),
                    by_weather={str(k): score(v) for k, v in by_weather.items()},
                    **score(idx),
                )
            )
    return result


def reference_plan():
    """Load the literal point-flight requests, independent of the current built-in preset."""
    from importlib.resources import files

    path = files("deeptelecom").joinpath("datasets", "corpus-v1.json")
    plan = CorpusPlan.model_validate_json(path.read_bytes())
    if digest(canonical(plan.model_dump())) != REFERENCE_SHA256:
        raise ValueError("frozen reference plan changed")
    return plan


def _task_id(plan_sha256, task):
    if task == EchoTask() and plan_sha256 == REFERENCE_SHA256:
        return "DT-QuadEcho-v1"
    return "DT-Echo-custom-v1"


def _identity(root, task):
    manifest = read(Path(root) / "manifest.json")
    return dict(
        benchmark=_task_id(manifest["plan_sha256"], task),
        plan_sha256=manifest["plan_sha256"],
        corpus_sha256=hash_file(Path(root) / "manifest.json"),
        task=task.model_dump(),
        horizons=list(HORIZONS),
        physical_validation="unvalidated",
        source="simulation",
    )


def _extract(root, task):
    task = EchoTask.model_validate((task or EchoTask()).model_dump())
    identity = _identity(root, task)
    rows = forecast_rows(root, task, expected_sha256=identity["corpus_sha256"])
    identity["rows"] = {k: len(v.keys) for k, v in rows.items()}
    identity["flights"] = {k: len({row["source"] for row in v.keys}) for k, v in rows.items()}
    return rows, identity


def _ids(rows):
    return np.asarray([row["id"] for row in rows.keys])


def _csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def _prediction_blocks(test, results):
    """Yield a bounded number of CSV rows at a time, also used for bytewise verification."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            *test.keys[0],
            "method",
            "horizon",
            "real",
            "imag",
            "target_real",
            "target_imag",
            "error_energy",
            "target_energy",
        ]
    )
    for method, estimate in results.items():
        err, power = _energies(test.targets, estimate)
        for i, meta in enumerate(test.keys):
            for j, h in enumerate(HORIZONS):
                actual, guess = test.targets[i, j], estimate[i, j]
                writer.writerow(
                    [
                        *meta.values(),
                        method,
                        h,
                        float(guess.real),
                        float(guess.imag),
                        float(actual.real),
                        float(actual.imag),
                        float(err[i, j]),
                        float(power[i, j]),
                    ]
                )
            if (i + 1) % 256 == 0:
                yield out.getvalue().encode()
                out.seek(0)
                out.truncate()
    if out.tell():
        yield out.getvalue().encode()


def _save(out, writer):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".echo-") as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        result = writer(stage)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return result


def export_forecast(root, out, task=None):
    """Separate a model's inputs from native artifacts and test labels."""

    def stage(path):
        rows, identity = _extract(root, task)
        for part, batch in rows.items():
            arrays = dict(row_id=_ids(batch), observed=batch.observed)
            if part != "test":
                arrays["target"] = batch.targets
            np.savez(path / f"{part}.npz", **arrays)
        (path / "index.csv").write_bytes(_csv([k for batch in rows.values() for k in batch.keys]))
        hashes = {f.name: hash_file(f) for f in path.iterdir()}
        write(path / "task.json", {**identity, "outputs": hashes})
        return identity

    return _save(out, stage)


def _submission(path, test):
    from zipfile import BadZipFile, ZipFile

    try:
        with ZipFile(path) as z:
            if (
                sorted(z.namelist()) != ["prediction.npy", "row_id.npy"]
                or sum(i.file_size for i in z.infolist()) > 512 * len(test.keys) + 4096
            ):
                raise ValueError("expected row_id and prediction only")
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["row_id"]
            prediction = archive["prediction"]
    except (BadZipFile, EOFError) as exc:
        raise ValueError("invalid prediction archive") from exc
    if ids.dtype.kind != "U" or not np.array_equal(ids, _ids(test)):
        raise ValueError("prediction rows missing, out of order or stale")
    if (
        prediction.dtype.kind != "c"
        or prediction.shape != test.targets.shape
        or not np.isfinite(prediction).all()
    ):
        raise ValueError("invalid prediction tensor")
    return prediction


def score_submission(root, path, task=None):
    rows, identity = _extract(root, task)
    rows = rows["test"]
    pred = _submission(path, rows)
    return dict(
        **identity,
        submission_sha256=hash_file(Path(path)),
        metrics=metrics(rows, pred),
        scope="Local evaluation only. External predictors are not sandboxed or certified.",
    )


def _report(identity, results, test, audit, folder):
    files = ["predictions.csv", *(f"{k}.npz" for k in METHODS)]
    return dict(
        **identity,
        baselines=list(METHODS),
        scope="Independent simulated echo forecast, repeated conditions share flights.",
        order=ORDER,
        lag_penalties=list(PENALTIES),
        fits=audit,
        code_sha256=hash_file(Path(__file__)),
        scores={k: metrics(test, v) for k, v in results.items()},
        outputs={f: hash_file(folder / f) for f in files},
    )


def run_benchmark(root, out, task=None):
    def stage(path):
        rows, identity = _extract(root, task)
        results, audit = _baselines(rows)
        test = rows["test"]
        for method, pred in results.items():
            np.savez(path / f"{method}.npz", row_id=_ids(test), prediction=pred)
        with (path / "predictions.csv").open("xb") as f:
            f.writelines(_prediction_blocks(test, results))
        report = _report(identity, results, test, audit, path)
        write(path / "manifest.json", report)
        return report

    return _save(out, stage)


def verify_benchmark(root, out):
    """Restore splits, refit on train/validation, compare raw predictions, then recompute NMSE."""
    out = Path(out)
    expected = {"manifest.json", "predictions.csv", *(f"{name}.npz" for name in METHODS)}
    if (
        out.is_symlink()
        or {p.name for p in out.iterdir()} != expected
        or any(p.is_symlink() for p in out.iterdir())
    ):
        raise ValueError("invalid forecast artifact inventory")
    supplied = read(out / "manifest.json")
    task = EchoTask.model_validate(supplied["task"])
    rows, identity = _extract(root, task)
    fresh, fits = _baselines(rows)
    test = rows["test"]
    predictions = {method: _submission(out / f"{method}.npz", test) for method in METHODS}
    for method, pred in predictions.items():
        np.testing.assert_allclose(pred, fresh[method], rtol=1e-7, atol=1e-20, err_msg=method)
    if len(supplied["fits"]) != len(fits):
        raise ValueError("unexpected fits")
    for candidate, computed in zip(supplied["fits"], fits, strict=True):
        for k in ("real", "imag"):
            if np.shape(candidate[k]) != np.shape(computed[k]):
                raise ValueError("unexpected coefficient shape")
            np.testing.assert_allclose(computed[k], candidate[k], rtol=1e-6, atol=1e-8)
            computed[k] = candidate[k]
    if canonical(_report(identity, predictions, test, fits, out)) != canonical(supplied):
        raise ValueError("forecast report differs from re-evaluation")
    with (out / "predictions.csv").open("rb") as f:
        for block in _prediction_blocks(test, predictions):
            if f.read(len(block)) != block:
                raise ValueError("prediction rows differ from test windows")
        if f.read(1):
            raise ValueError("unexpected trailing prediction rows")
    return {
        **identity,
        "integrity": "PASS",
        "refit": "PASS",
        "methods": list(METHODS),
        "predictions": len(test.keys) * len(METHODS) * len(HORIZONS),
    }
