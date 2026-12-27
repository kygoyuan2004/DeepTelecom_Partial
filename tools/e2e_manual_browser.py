"""Visible controls of the public site, using an isolated Playwright profile.

No injected JavaScript. Result files are selected after two independent network
blocks, without uploads. A new page is configured by hand for readback.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit
from zipfile import ZipFile

ORIGIN = "https://deeptelecom.github.io"
ROAD = ((123, -59, 1.5), (147, -83, 1.5))
ROOF = ((30, 60, 125), (36, 60, 125))
CONFIG_PINS = {
    "city": "cc34390b735570b8956535753737ddb4c34895d7a1ebac31d84311799a9820bd",
    "mini": "0b2219582da54b1eb5a74818c19bec252012d772e0d4d961ecb99a40dbdf8a7d",
    "mid": "bc242620871b76711ad329bf0b903bb03cb5a56a043d2ed427f3bb50f3102abd",
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def payload(path):
    selected = (
        ("scenario.yaml", "run.json", "positions.csv")
        if path.name == "uav.zip"
        else ("config.json",)
    )
    result = {}
    with ZipFile(path) as z:
        check(len(set(z.namelist())) == len(z.namelist()), "duplicate entries")
        for name in selected:
            check(z.getinfo(name).file_size <= 4_000_000, "oversize data")
            result[name] = z.read(name)
    return result


@contextmanager
def checkout(site_root=None):
    """Serve the selected website worktree on loopback. Only the site subdirectory is exposed."""
    base = (
        Path(site_root)
        if site_root is not None
        else Path(__file__).resolve().parents[2] / "deeptelecom.github.io"
    )
    root = (base / "site").resolve(strict=True)
    names = (
        "index.html",
        "generate.js",
        "app.js",
        "platform.js",
        "platform-examples.js",
        "uavmode.js",
    )
    before = {name: sha(root / name) for name in names}

    class Static(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_head(self):
            file = Path(self.translate_path(self.path))
            if file.is_dir():
                file = file / "index.html"
            if (
                not file.resolve().is_relative_to(root)
                or not file.is_file()
                or any(p.startswith(".") for p in file.relative_to(root).parts)
            ):
                self.send_error(404)
                return None
            return super().send_head()

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Static, directory=str(root))) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", before
        finally:
            server.shutdown()
            thread.join()
    check(before == {name: sha(root / name) for name in names}, "website checkout changed")


@contextmanager
def site(channel, origin=ORIGIN):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel, headless=True)
        try:
            context = browser.new_context(
                viewport={"width": 1500, "height": 950},
                service_workers="block",
                accept_downloads=True,
                reduced_motion="reduce",
            )
            scripts = {}
            forwarded = []
            state = dict(
                browser=channel,
                version=browser.version,
                offline=False,
                allowed_after_offline=0,
                blocked_after_offline=0,
                external_requests_blocked=0,
                site_sha256=scripts,
            )

            def guard(route):
                request = route.request
                if state["offline"]:
                    state["blocked_after_offline"] += 1
                    return route.abort()
                if not request.url.startswith(origin + "/") or request.method not in {
                    "GET",
                    "HEAD",
                }:
                    state["external_requests_blocked"] += 1
                    return route.abort()
                forwarded.append(state["offline"])
                route.continue_()

            def record(response):
                url = urlsplit(response.url)
                if (
                    url.netloc == urlsplit(origin).netloc
                    and response.status == 200
                    and (url.path == "/" or url.path.endswith(".js"))
                ):
                    key = url.path
                    value = digest(response.body())
                    if key in scripts and scripts[key] != value:
                        state["site_changed"] = True
                    scripts[key] = value

            context.route("**/*", guard)
            context.route_web_socket("**/*", lambda ws: ws.close())
            context.on("response", record)
            yield context, state
            state["allowed_after_offline"] = sum(forwarded)
            state["first_party_get_or_head"] = len(forwarded)
            check(not any(forwarded), "network unexpectedly enabled during readback")
            check(
                not state.get("site_changed")
                and {"/", "/generate.js", "/app.js"} <= scripts.keys(),
                "site code unavailable or changed during the session",
            )
        finally:
            browser.close()


def open_form(context, kind, origin=ORIGIN):
    page = context.new_page()
    page.set_default_timeout(18000)
    page.goto(origin + "/#" + kind, wait_until="domcontentloaded", timeout=60000)
    check(page.url.startswith(origin + "/"), "unexpected browser origin")
    page.locator("#gdl" if kind == "generate" else "#u-kit:enabled").wait_for(
        state="visible", timeout=60000
    )
    return page


def input_number(box, value):
    box.fill(str(value))
    box.press("Tab")


def route_points(page, points):
    for i, point in enumerate(points):
        page.locator("#gadd").click()
        for j, value in enumerate(point):
            input_number(page.locator(f'#gpts input[data-n="{i}"][data-k="{j}"]'), value)
    page.locator("#gdl:enabled").wait_for(state="visible")


def configure(page, name):
    route_points(page, ROAD if name == "city" else ROOF)
    if name != "city":
        for j, value in enumerate((0, 0, 130)):
            input_number(page.locator(f'#gbst input[data-b="0"][data-k="{j}"]'), value)
        size = 1 if name == "mini" else 4
        for k, value in (("f", 3.5), ("r", size), ("c", size), ("d", int(name == "mid"))):
            input_number(page.locator("#g-" + k), value)
        for key in ("diff", "cov"):
            page.locator("#g-" + key).uncheck()
    preview = page.locator("#gcfg").text_content().encode()
    check(digest(preview) == CONFIG_PINS[name], f"{name} on-screen configuration changed")
    return preview


def file_controls(page):
    items = []
    for control in page.locator('input[type="file"]').all():
        items.append(
            dict(
                id=control.get_attribute("id"),
                accept=control.get_attribute("accept"),
                visible=control.is_visible(),
                label=control.get_attribute("aria-label"),
            )
        )
    return items


def archive(page, folder, name):
    button = page.locator("#u-kit" if name == "uav" else "#gdl")
    target = folder / (name + ".zip")
    with page.expect_download(timeout=60000) as event:
        button.click()
    event.value.save_as(target)
    members = payload(target)
    if name != "uav":
        check(digest(members["config.json"]) == CONFIG_PINS[name], name + " ZIP config")
        (folder / (name + ".json")).write_bytes(members["config.json"])
    return dict(
        button=button.inner_text(),
        filename=event.value.suggested_filename,
        sha256=sha(target),
        data={k: digest(v) for k, v in members.items()},
        summary=page.locator("#u-sum" if name == "uav" else "#gsum").inner_text(),
    )


def capture(folder, channel, case=None):
    folder.mkdir(parents=True, exist_ok=False)
    archives = {}
    note, initial = None, None
    with site(channel) as (context, state):
        for name in CONFIG_PINS:
            if case and case != name:
                continue
            page = open_form(context, "generate")
            if not initial:
                initial = page.locator("#gsum").inner_text()
                check(
                    page.locator("#gdl").is_disabled(), "site unexpectedly has a default receiver"
                )
            configure(page, name)
            archives[name] = archive(page, folder, name)
            page.screenshot(path=folder / (name + ".png"))
            page.close()
        if case in (None, "uav"):
            page = open_form(context, "uav")
            archives["uav"] = archive(page, folder, "uav")
            note = page.locator("#u-export-note").inner_text()
            summary = page.locator('[data-v="generate"]').inner_text()
            check(
                "2,048 snapshots" in note and "28 GHz" in summary and "25 points" in summary,
                "UAV default changed",
            )
            (folder / "uav-visible.txt").write_text(summary, encoding="utf8")
            page.screenshot(path=folder / "uav.png")
    report = dict(
        origin=ORIGIN,
        initial_city=initial,
        archives=archives,
        source=state,
        uav_note=note,
        screenshots={f.name: sha(f) for f in folder.glob("*.png")},
    )
    save(folder / "capture.json", report)
    return report


def numeric(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def compare_chart(path_d, rows, duration):
    """Check every displayed M/L vertex in the public SVG's native coordinates."""
    points = [(float(x), float(y)) for x, y in re.findall(r"[ML]([\d.]+)\s+([\d.]+)", path_d)]
    values = [float(row["path_gain_db"]) for row in rows]
    low, high = min(values), max(values)
    pad = max(0.1, (high - low) * 0.09)
    error = 0.0
    for i, ((x, y), gain) in enumerate(zip(points, values, strict=True)):
        target_x = 47 + 286 * i / duration
        target_y = 12 + 124 * (high + pad - gain) / (high - low + 2 * pad)
        error = max(error, abs(x - target_x), abs(y - target_y))
    check(error <= 0.005001, "displayed gain curve coordinates")
    return error


def choose(page, files):
    with page.expect_file_chooser() as chooser:
        page.locator("#grfiles").click()
    chooser.value.set_files(files)


def read_route(page, folder, source, label):
    from playwright.sync_api import expect

    rows = list(csv.DictReader(io.StringIO((source / "summary.csv").read_text(encoding="utf8"))))
    check(len(rows) == 23, "unexpected city summary")
    route = page.locator("#grsvg")
    choose(page, [source / "metadata.json", source / "summary.csv"])
    expect(page.locator("#grfeedback")).to_contain_text("Loaded matching results", timeout=16000)
    check(
        page.locator("#grexit").is_visible() and "your run" in page.locator("#grnote").inner_text(),
        "website did not switch to imported run",
    )
    summary = {
        k: page.locator("#gr" + k).inner_text()
        for k in ("feedback", "info", "count", "note", "velocity")
    }
    check(
        numeric(summary["info"]) == [28, 23, 1]
        and numeric(summary["count"]) == [1]
        and numeric(summary["velocity"]) == [1.5, 5.4],
        "website station, clock or speed",
    )
    check(
        page.locator("#grlist span").inner_text() == "Sionna run"
        and page.locator("#grlist b").inner_text() == "BS 1",
        "chart source",
    )
    if page.locator("#grplay").inner_text() == "Pause":
        page.locator("#grplay").click()
    duration = math.dist(*ROAD) / 1.5
    path_d = route.locator('path[data-bs="1"]').get_attribute("d")
    error = compare_chart(path_d, rows, duration)
    (folder / (label + ".svg")).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 344 178">'
        + route.inner_html()
        + "</svg>",
        encoding="utf8",
    )
    box = route.bounding_box()
    scale = min(box["width"] / 344, box["height"] / 178)
    values = []
    for index, row in enumerate(rows):
        x = box["width"] / 2 + scale * (47 + 286 * index / duration - 172)
        route.click(position=dict(x=x, y=box["height"] / 2))
        clock = page.locator("#grnow").inner_text()
        shown = page.locator("#grlist strong").inner_text()
        check(numeric(clock) == [index, round(duration, 2)], "wrong sample clock")
        check(
            shown.endswith(" dB") and numeric(shown) == [float(row["path_gain_db"])],
            "wrong station gain",
        )
        values.append(numeric(shown)[0])
        if index in {0, len(rows) - 1}:
            page.screenshot(path=folder / f"{label}-{index}.png")
    page.locator("#grexit").click()
    return dict(
        **summary,
        samples=len(values),
        gain_db=values,
        max_svg_grid_error=error,
        metadata_sha256=sha(source / "metadata.json"),
        summary_sha256=sha(source / "summary.csv"),
    )


def readback(folder, downloads, results, channel, site_root=None):
    from playwright.sync_api import expect

    folder.mkdir(parents=True, exist_ok=False)
    with checkout(site_root) as (origin, files), site(channel, origin) as (context, state):
        state.update(readback_target="local website checkout", checkout_sha256=files)
        page = open_form(context, "generate", origin)
        configure(page, "city")
        uav = open_form(context, "uav", origin)
        state["offline"] = True
        context.set_offline(True)
        uav_controls = file_controls(uav)
        check(
            not uav.locator("#grresults").is_visible()
            and not any(c["visible"] for c in uav_controls),
            "recheck new UAV import controls",
        )
        uav.screenshot(path=folder / "uav-mode.png")
        uav.close()
        page.locator("#grresults summary").click()
        controls = file_controls(page)
        check(
            {c["id"] for c in controls} == {"gimp", "grfiles", "dtp-file"}
            and all(".npz" not in (c["accept"] or "") for c in controls),
            "check changed site imports",
        )
        original = results / "cli" / "city"
        bad = (original / "summary.csv").read_bytes() + b"\n"
        choose(
            page,
            [
                dict(
                    name="metadata.json",
                    mimeType="application/json",
                    buffer=(original / "metadata.json").read_bytes(),
                ),
                dict(name="summary.csv", mimeType="text/csv", buffer=bad),
            ],
        )
        expect(page.locator("#grfeedback")).to_contain_text("checksum", timeout=16000)
        expect(page.locator("#grfeedback")).to_contain_text("does not match")
        check(not page.locator("#grexit").is_visible(), "wrong CSV entered the viewer")
        negative = page.locator("#grfeedback").inner_text()
        check(not page.locator("#grmodel").is_hidden(), "preview unavailable")
        paths = {
            name: read_route(page, folder, results / name / "city", name) for name in ("cli", "sdk")
        }
    for key, name in [
        ("/", "index.html"),
        ("/generate.js", "generate.js"),
        ("/app.js", "app.js"),
        ("/platform.js", "platform.js"),
    ]:
        check(state["site_sha256"].get(key) == files[name], "reader differs from local checkout")
    state["export_scripts_match"] = {
        k: state["site_sha256"].get(k) == v
        for k, v in read(downloads / "capture.json")["source"]["site_sha256"].items()
    }
    result = dict(
        routes=paths,
        negative_control=negative,
        source=state,
        city_controls=controls,
        uav_controls=uav_controls,
        captures={f.name: sha(f) for f in folder.iterdir() if f.suffix in (".png", ".svg")},
    )
    save(folder / "readback.json", result)
    return result
