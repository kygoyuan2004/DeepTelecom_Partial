"""Command line adapter to corpus and forecasting SDKs."""

from argparse import ArgumentParser
from pathlib import Path

from . import benchmark, corpus


def register(sub):
    actions = sub.add_parser(
        "corpus", help="paired simulation data and causal echo prediction"
    ).add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan", help="write editable grouped flight requests")
    plan.add_argument("--backend", choices=["point", "joint"], default="point")
    plan.add_argument(
        "--counts",
        type=int,
        nargs=3,
        metavar=("TRAIN", "VALIDATION", "TEST"),
        default=corpus.DEFAULT_COUNTS,
    )
    plan.add_argument("--seed", type=int, default=corpus.DEFAULT_SEED)
    plan.add_argument("--carriers-hz", type=float, nargs="+")
    plan.add_argument("--rain-mm-h", type=float, nargs="+", default=(0.0, 25.0))
    plan.add_argument("--out", type=Path, required=True)
    actions.add_parser("reference", help="write the fixed DT-QuadEcho-v1 requests").add_argument(
        "--out", type=Path, required=True
    )
    for name in ["validate", "generate", "verify", "export", "benchmark", "score", "submit"]:
        a = actions.add_parser(name)
        a.add_argument(
            "path", type=Path, metavar="PLAN" if name in ("validate", "generate") else "CORPUS"
        )
        if name == "generate":
            a.add_argument("--resume", action="store_true")
            a.add_argument("--max-new", type=int)
        if name == "verify":
            a.add_argument("--expect-sha256")
        if name in ("generate", "export", "benchmark"):
            a.add_argument("--out", type=Path, required=True)
        if name in ("export", "benchmark", "submit"):
            a.add_argument("--history", type=int, default=123)
            group = a.add_mutually_exclusive_group()
            group.add_argument("--snr-db", type=float, default=20.0)
            group.add_argument("--clean-only", action="store_true")
            a.add_argument(
                "--noisy-only",
                action="store_true",
                help="omit clean histories from noisy evaluation",
            )
        if name in ("score", "submit"):
            a.add_argument(
                "artifact",
                type=Path,
                metavar="RESULT_DIR" if name == "score" else "PREDICTIONS.npz",
            )


def run(args):
    action = args.action
    if action in ("plan", "reference", "validate"):
        if action == "plan":
            p = corpus.make_plan(
                args.backend,
                counts=args.counts,
                seed=args.seed,
                carriers_hz=args.carriers_hz,
                rain_mm_h=args.rain_mm_h,
            )
        elif action == "reference":
            p = benchmark.reference_plan()
        else:
            p = corpus.CorpusPlan.load(args.path)
        if action != "validate":
            p.save(args.out)
        jobs = p.jobs()
        return dict(
            flights=len(p.flights),
            shards=len(jobs),
            backend=p.backend,
            series=sum(len(j.frequencies) * len(j.stations) for j in jobs),
        )
    if action == "generate":
        return corpus.generate_corpus(
            corpus.CorpusPlan.load(args.path), args.out, resume=args.resume, max_new=args.max_new
        )
    if action == "verify":
        return corpus.verify_corpus(args.path, expected_sha256=args.expect_sha256)
    if action == "score":
        return benchmark.verify_benchmark(args.path, args.artifact)
    task = benchmark.EchoTask(
        history=args.history,
        snr_db=None if args.clean_only else args.snr_db,
        include_clean=not args.noisy_only,
    )
    if action == "export":
        return benchmark.export_forecast(args.path, args.out, task)
    if action == "submit":
        return benchmark.score_submission(args.path, args.artifact, task)
    report = benchmark.run_benchmark(args.path, args.out, task)
    return {
        k: report[k]
        for k in ("benchmark", "plan_sha256", "rows", "flights", "baselines", "physical_validation")
    }


if __name__ == "__main__":
    import json

    parser = ArgumentParser()
    register(parser.add_subparsers(dest="op", required=True))
    print(json.dumps(run(parser.parse_args()), indent=2))
