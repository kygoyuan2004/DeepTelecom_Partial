"""Official Generate ZIP and city-reference command line."""

from pathlib import Path

from . import official as city


def register(sub):
    actions = sub.add_parser(
        "official", help="Run a city config.json or Generate ZIP"
    ).add_subparsers(dest="action", required=True)
    for name in ("ris", "verify-ris"):
        p = actions.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument("channel", type=Path)
        p.add_argument("path", type=Path, metavar="PLAN" if name == "ris" else "RESULT")
        p.add_argument("--expect-sha256")
        p.add_argument("--channel-sha256")
        if name == "ris":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
        else:
            p.add_argument("--retrace-device", choices=["cpu", "gpu"])
    for name in ("analyze", "verify-channel", "map", "verify-map"):
        p = actions.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument(
            "path", type=Path, metavar="PLAN" if name in ("analyze", "map") else "CHANNEL"
        )
        p.add_argument("--expect-sha256")
        if name in ("analyze", "map"):
            p.add_argument("--out", type=Path, required=True)
    for cmd in ("check", "generate", "verify", "compare", "replay", "route"):
        p = actions.add_parser(cmd)
        p.add_argument("path", type=Path)
        if cmd in ("generate", "check", "replay"):
            p.add_argument(
                "--device", choices=["cpu", "gpu"], default=None if cmd == "replay" else "cpu"
            )
        if cmd in ("compare", "verify", "replay"):
            p.add_argument("--expect-sha256")
        if cmd in ("generate", "replay", "route"):
            p.add_argument("--out", type=Path, required=True)
        if cmd == "compare":
            p.add_argument("--reference", type=Path, required=True)


def run(args):
    cmd = args.action
    if cmd in ("ris", "verify-ris"):
        from .city_ris import assist_city, load_city_ris_plan, verify_city_ris

        pins = dict(expected_sha256=args.expect_sha256, channel_sha256=args.channel_sha256)
        if cmd == "ris":
            return assist_city(
                args.source,
                args.channel,
                load_city_ris_plan(args.path),
                args.out,
                device=args.device,
                **pins,
            )
        return verify_city_ris(
            args.source, args.channel, args.path, retrace_device=args.retrace_device, **pins
        )
    if cmd in ("map", "verify-map"):
        from .city_map import analyze_coverage, load_map_plan, verify_city_map

        if cmd == "map":
            return analyze_coverage(
                args.source, load_map_plan(args.path), args.out, expected_sha256=args.expect_sha256
            )
        return verify_city_map(args.source, args.path, expected_sha256=args.expect_sha256)
    if cmd in ("analyze", "verify-channel"):
        from .city_channel import analyze_city, load_analysis, verify_city_analysis

        if cmd == "analyze":
            return analyze_city(
                args.source, load_analysis(args.path), args.out, expected_sha256=args.expect_sha256
            )
        return verify_city_analysis(args.source, args.path, expected_sha256=args.expect_sha256)
    if cmd == "verify":
        return city.verify_official(args.path, expected_sha256=args.expect_sha256)
    if cmd == "compare":
        return city.compare_official(args.path, args.reference, expected_sha256=args.expect_sha256)
    if cmd == "replay":
        from .bundle import read

        city.verify_official(args.path, expected_sha256=args.expect_sha256)
        if args.device is None:
            args.device = read(args.path / "metadata.json")["preflight"]["device"]
    c = city.load_official(args.path)
    if cmd == "check":
        return city.validate_official(c, device=args.device)
    if cmd == "route":
        import csv

        status = city.validate_official(c)
        pos, vel = city.city_route(c.receiver)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["sample", "time_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"])
            for i, (x, v) in enumerate(zip(pos, vel, strict=True)):
                w.writerow(
                    [
                        i,
                        "" if c.receiver.mode == "points" else i * c.receiver.sample_every_s,
                        *x,
                        *v,
                    ]
                )
        return status
    return city.generate_official(c, args.out, device=args.device)
