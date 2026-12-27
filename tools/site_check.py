"""Use the website checkout's existing SDK kits and read verified values in its Results pane.

Run the site verification/platform_bridge.py --out command first. We never execute
downloaded text. Inputs and hard-coded CLI calls are kept under a fresh output root.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

from .e2e_managed import Session, file_sha, read, require, save
from .e2e_manual_browser import checkout, open_form, site

CITY = [
    "check config.json --device cpu",
    "generate config.json --out city --device cpu",
    "verify city",
    "analyze city analysis.json --out channel",
    "verify-channel city channel",
    "ris city channel ris.json --out assisted --device cpu",
    "verify-ris city channel assisted",
    "map city map.json --out coverage",
    "verify-map city coverage",
]
QUERY = "运行联合仿真，雨强25mm/h，RIS聚焦"
KITS = {
    "map": ["config.json", "analysis.json", "map.json", "ris.json"],
    "flight": ["flight.zip"],
    "joint": ["config.json"],
    "agent": [],
}


def solve(kits, out, python):
    out.mkdir(parents=True)
    snapshots = {}
    for label, files in KITS.items():
        here = out / label
        here.mkdir()
        source = kits / label
        snapshots[label] = {"zip_sha256": file_sha(source / "download.zip")}
        with ZipFile(source / "download.zip") as z:
            names = [*files, "RUN.txt"]
            require(sorted(z.namelist()) == sorted(names), "unexpected kit")
            for name in names:
                p = source / name
                require(
                    p.stat().st_size <= 20_000_000
                    and z.getinfo(name).file_size == p.stat().st_size
                    and z.read(name) == p.read_bytes(),
                    "changed kit member",
                )
                shutil.copyfile(p, here / name)
                snapshots[label][name] = file_sha(p)
    save(out / "inputs.json", snapshots)
    plan = Session(out / "agent", python)
    proposal = plan("plan", "managed", "plan", QUERY, "--out", "plan.json")
    resolved = read(out / "agent/plan.json")
    job = resolved["jobs"][0]
    require(
        proposal["plan_sha256"] == file_sha(out / "agent/plan.json")
        and resolved["request"] == QUERY
        and len(resolved["jobs"]) == 1
        and job["kind"] == "joint"
        and not resolved["network_actions"]
        and not resolved["uploads"],
        "unexpected proposal",
    )
    c = job["config"]["link"]
    require(
        c["ris"]["mode"] == "focus"
        and c["weather"]["rain_rate_mm_h"] == 25
        and c["weather"]["rain_enabled"],
        "wrong experiment",
    )
    pin = plan("run", "managed", "run", QUERY, "--proposal", "plan.json", "--out", "result")["pin"]
    plan("verify", "managed", "verify", "result", "--pin", pin)
    summary = plan("explain", "managed", "explain", "result", "--pin", pin)
    save(out / "agent/explanation.json", summary)
    (out / "agent/receipt.sha256").write_text(pin + "\n", encoding="ascii")
    flight = Session(out / "flight", python)
    opts = ["--model", "free-space-point", "--power-dbm", "30"]
    flight("inspect", "official-uav", "inspect", "flight.zip")
    mapping = flight("generate", "official-uav", "generate", "flight.zip", *opts, "--out", "echo")
    flight(
        "verify",
        "official-uav",
        "verify",
        "flight.zip",
        "echo",
        *opts,
        "--expect-sha256",
        mapping["mapping_sha256"],
    )
    joint = Session(out / "joint", python)
    for instruction in (
        "validate config.json",
        "generate config.json --out result",
        "verify result",
    ):
        joint(instruction.split()[0], "joint", *instruction.split())
    city = Session(out / "map", python)
    for line in CITY:
        city(line.split()[0], "official", *line.split())
    logs = {k: file_sha(out / k / "commands.jsonl") for k in KITS}
    save(
        out / "verified.json",
        dict(
            query=QUERY,
            plan=proposal["plan_sha256"],
            receipt=pin,
            mapping=mapping["mapping_sha256"],
            commands=logs,
            inputs_sha256=file_sha(out / "inputs.json"),
            reports={key: file_sha(out / key) for key in REPORTS},
        ),
    )


REPORTS = [
    "map/city/metadata.json",
    "map/channel/analysis.csv",
    "map/assisted/assist.json",
    "map/assisted/summary.csv",
    "map/coverage/map.json",
    "flight/echo/mapping.json",
    "joint/result/joint.json",
    "agent/result/receipt.json",
    "agent/explanation.json",
]


def _expected(file):
    if file.suffix == ".json":
        return read(file)
    with file.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if file.name == "analysis.csv":
        scenarios = {}
        for key in sorted({r["scenario"] for r in rows}):
            links = [r for r in rows if r["scenario"] == key]
            levels = [
                float(r["received_power_dbm"])
                for r in links
                if r["received_power_dbm"] and math.isfinite(float(r["received_power_dbm"]))
            ]
            scenarios[key] = dict(
                links=len(links), detected=len(levels), peak_power_dbm=max(levels, default=None)
            )
        require(set(scenarios) == {"raw", "weather"}, "missing weather comparison")
        return {"scenarios": scenarios}
    scores = [
        float(r["gain_db"]) for r in rows if r["gain_db"] and math.isfinite(float(r["gain_db"]))
    ]
    return {
        "summary": dict(
            gain_min_db=min(scores),
            gain_max_db=max(scores),
            gain_mean_db=float(f"{sum(scores) / len(scores):.7g}"),
            improved=sum(x > 0 for x in scores),
            degraded=sum(x < 0 for x in scores),
            compared=len(scores),
            excluded=len(rows) - len(scores),
        )
    }


def _tiles(page):
    result = {}
    for span in page.locator("#dtp-stats span").all():
        val = span.locator("strong").text_content()
        key = span.text_content().removesuffix(val)
        result[key] = val
    return result


def _read_one(page, src):
    from playwright.sync_api import expect

    expected = _expected(src)
    page.set_input_files("#dtp-file", src)
    expect(page.locator("#dtp-name")).to_contain_text(src.name)
    expect(page.locator("#dtp-report")).to_be_visible()
    expect(page.locator("#dtp-error")).to_be_empty()
    text = page.locator("#dtp-report").text_content()
    require("preview truncated" not in text, "preview clipped for " + src.name)
    shown = json.loads(text)
    for key, value in expected.items():
        require(
            key in shown and shown[key] == value,
            "different report value " + key + " for " + src.name,
        )
    cards = _tiles(page)
    if src.suffix == ".json":
        require(shown == expected, "different JSON report")
    elif src.name == "analysis.csv":
        for k, row in expected["scenarios"].items():
            power = row["peak_power_dbm"]
            tile = cards[k + " peak (dBm)"]
            if power is not None:
                require(math.isclose(float(tile), power, rel_tol=5.1e-7), "peak power tile")
            else:
                require(tile == "No signal", "missing link")
    else:
        require(
            math.isclose(
                float(cards["gain mean db"]), expected["summary"]["gain_mean_db"], rel_tol=5.1e-7
            ),
            "RIS gain tile",
        )
    return dict(
        sha256=file_sha(src),
        verified=list(expected) if src.suffix == ".csv" else "complete JSON",
        cards=cards,
        displayed=expected if src.suffix == ".csv" else None,
    )


def readback(out, site_root, channel):
    from playwright.sync_api import expect

    from .e2e_managed import sha

    manifest = read(out / "verified.json")
    require(file_sha(out / "inputs.json") == manifest["inputs_sha256"], "changed input list")
    for name, info in read(out / "inputs.json").items():
        require(
            file_sha(out / name / "commands.jsonl") == manifest["commands"][name],
            "changed commands",
        )
        for leaf, pin in info.items():
            if leaf != "zip_sha256":
                require(file_sha(out / name / leaf) == pin, "changed input")
    capture = out / "browser"
    capture.mkdir()
    results = {}
    with checkout(site_root) as (origin, sources), site(channel, origin) as (context, state):
        page = open_form(context, "generate", origin)
        page.locator("#platform summary").click()
        page.locator("#platform [data-pane=results]").click()
        state["offline"] = True
        context.set_offline(True)
        page.set_input_files(
            "#dtp-file", dict(name="invalid.csv", mimeType="text/csv", buffer=b"bad")
        )
        expect(page.locator("#dtp-error")).not_to_be_empty()
        negative = page.locator("#dtp-error").text_content()
        for i, path in enumerate(REPORTS):
            file = out / path
            require(file_sha(file) == manifest["reports"][path], "unverified report " + path)
            row = _read_one(page, file)
            shot = capture / f"report-{i:02}.png"
            page.locator("#platform").screenshot(path=shot)
            results[path] = dict(**row, screenshot_sha256=file_sha(shot))
            print(path, row["cards"], flush=True)
    for key, name in [
        ("/", "index.html"),
        ("/generate.js", "generate.js"),
        ("/platform.js", "platform.js"),
        ("/app.js", "app.js"),
    ]:
        require(sources[name] == state["site_sha256"][key], "website checkout mismatch")
    audit = dict(
        schema_id="deeptelecom-checkout-readback-v1",
        status="PASS",
        website="local checkout / site",
        inputs=read(out / "inputs.json"),
        manifest=manifest,
        manifest_sha256=sha((out / "verified.json").read_bytes()),
        source=sources,
        browser=state,
        negative=negative,
        results=results,
        physical_validation="unvalidated",
        limits="Existing local report reader. No live deployment, authentication by the viewer or raw IQ playback.",
    )
    save(capture / "audit.json", audit)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["solve", "readback"])
    parser.add_argument("--kits", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site-root", type=Path)
    parser.add_argument("--sdk-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--channel", default="chrome")
    args = parser.parse_args()
    if args.stage == "solve":
        if args.kits is None:
            parser.error("specify --kits from the checkout's platform_bridge.py")
        solve(args.kits, args.out, args.sdk_python)
        print("Verified all kits")
    else:
        report = readback(args.out, args.site_root, args.channel)
        if args.evidence:
            save(args.evidence, report)
        print(report["status"], len(report["results"]))
