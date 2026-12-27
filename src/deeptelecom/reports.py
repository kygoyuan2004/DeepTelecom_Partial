"""Physical identities independent of the bundle checksum tree."""

import html

import numpy as np

from .channels import C, db, response


def physics(c, d, *, object_map=None):
    from .geometry_check import validate_geometry

    validate_geometry(c, d, object_map=object_map)
    backend = c.solver.backend

    def close(key, target):
        np.testing.assert_allclose(
            d[key], target, rtol=2e-6, atol=1e-14, err_msg=key, equal_nan=False
        )

    for name, arr in d.items():
        if (
            (name.endswith("_dbm") and np.isposinf(arr).any())
            or arr.dtype.kind in "fc"
            and (
                np.isnan(arr).any()
                or (not name.endswith(("_db", "_dbm")) and not np.isfinite(arr).all())
            )
        ):
            raise ValueError(f"nonfinite {name}")
    if backend == "sionna":
        ok = d["valid"]
        if ok.shape[-1] > c.solver.padded_paths:
            raise ValueError("path tensor exceeds the output budget")
        if ok.shape[:2] != (len(c.receivers), len(c.transmitters)) or np.any(d["tau_s"][ok] <= 0):
            raise ValueError("invalid path axes/delay")
        np.testing.assert_allclose(
            d["lengths_m"].sum(-1)[ok], d["tau_s"][ok] * C, rtol=2e-5, atol=0.0002
        )
        for key, expected in response(c, d).items():
            close(key, expected)
        if not c.propagation.specular and c.scene.id in ("room", "blocked", "outdoor", "reflector"):
            for i, rx in enumerate(c.receivers):
                for j, tx in enumerate(c.transmitters):
                    dist = np.linalg.norm(np.subtract(tx.position_m, rx.position_m))
                    from .layout import blocked as occluded

                    blocked = occluded(c.scene, tx.position_m, rx.position_m)
                    if ok[i, j].sum() != int(not blocked):
                        raise ValueError("LOS visibility mismatch")
                    if not blocked:
                        np.testing.assert_allclose(
                            d["tau_s"][i, j][ok[i, j]], dist / C, atol=1e-11, rtol=2e-6
                        )
                        if (
                            c.antenna.pattern == c.rx_array.pattern == "iso"
                            and c.antenna.polarization == c.rx_array.polarization
                            and rx.orientation_rad == tx.orientation_rad == [0, 0, 0]
                        ):
                            np.testing.assert_allclose(
                                20 * np.log10(abs(d["a_raw"][i, 0, j, 0][ok[i, j]])),
                                20 * np.log10(C / (4 * np.pi * c.radio.frequency_hz * dist)),
                                atol=0.01,
                                rtol=0,
                            )
        checks = [
            "absolute length/time",
            "visibility where analytic",
            "field attenuation",
            "PDP, gain, power, baseband CFR",
        ]
    elif backend == "point":
        from .uav import verify_echo

        verify_echo(c, d)
        checks = ["shared clock", "two-way field", "slant range", "STFT"]
    else:
        checks = ["passive cascade", "absolute delay", "coherent power"]
    return {"internal_consistency": "PASS", "checks": checks, "physical_validation": "unvalidated"}


def chart(title, xlabel, ylabel, x, y):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    ok = np.isfinite(y)
    return dict(title=title, xlabel=xlabel, ylabel=ylabel, x=x[ok].tolist(), y=y[ok].tolist())


def preview(c, d):
    b = c.solver.backend
    if b == "sionna":
        g = d["path_gain_db"]
        ok = d["valid"]
        summary = dict(
            valid_paths=int(ok.sum()),
            max_gain_db=float(g.max()) if np.isfinite(g).any() else None,
            first_ns=float(d["tau_s"][ok].min() * 1e9) if ok.any() else None,
            capacity_reached=bool(ok.sum(axis=(0, 2)).max() >= c.solver.max_paths),
        )
        charts = [
            chart(
                "Path power · RX 0 / TX 0",
                "Delay (ns)",
                "Power gain (dB)",
                d["tau_s"][0, 0] * 1e9,
                db(d["pdp"][0, 0]),
            ),
            chart(
                "CFR · first port pair",
                "Offset (MHz)",
                "Power gain (dB)",
                d["offsets_hz"] / 1e6,
                db(d["coherent_gain"][0, 0, 0, 0]),
            ),
        ]
    elif b == "ris":
        idx = np.argmin(abs(d["offsets_hz"]))
        summary = {
            k: float(v) if np.isfinite(v) else None
            for k, v in zip(
                ["off_dbm", "random_dbm", "focus1_dbm", "focus2_dbm", "focus_dbm", "selected_dbm"],
                d["strategy_dbm"][:, idx],
                strict=False,
            )
        }
        charts = [
            chart(
                "Panel cut",
                "Offset (m)",
                "Received power (dBm)",
                np.linspace(-c.ris.cut_half_span_m, c.ris.cut_half_span_m, 21),
                d["coverage_dbm"][1],
            ),
            chart(
                "Selected response",
                "Offset (MHz)",
                "Received power (dBm)",
                d["offsets_hz"] / 1e6,
                d["power_dbm"],
            ),
        ]
    else:
        summary = dict(
            samples=c.uav.samples,
            stations=len(c.transmitters),
            duration_ms=c.uav.samples * 1000 / c.radio.sample_rate_hz,
            stft_shape=list(d["stft"].shape),
        )
        charts = [
            chart(
                "Real echo · site 0",
                "Time (ms)",
                "Normalized field",
                d["time_s"] * 1000,
                d["echo"][0].real,
            ),
            chart(
                "Peak over frames",
                "Doppler (Hz)",
                "Relative magnitude (dB)",
                d["stft_frequency_hz"],
                d["stft_db"][0].max(-1),
            ),
        ]
    return dict(title=c.scene.id + " / " + b, summary=summary, charts=charts)


def figure(ch):
    x, y = np.array(ch["x"]), np.array(ch["y"])

    def scale(v):
        return (v - v.min()) / np.ptp(v) if np.ptp(v) else np.full_like(v, 0.5, dtype=float)

    def text(x, y, s, size=14):
        return (
            f'<text x="{x}" y="{y}" font-size="{size}" fill="#19314a">{html.escape(str(s))}</text>'
        )

    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="360" font-family="sans-serif"><rect width="100%" height="100%" fill="#fafcfd"/>'
    svg += text(30, 35, ch["title"], 21) + text(30, 62, ch["ylabel"]) + text(340, 342, ch["xlabel"])
    if len(x):
        points = list(zip(110 + 660 * scale(x), 286 - 200 * scale(y), strict=False))
        svg += '<path d="M100 78V295H780" stroke="#879aae" fill="none"/>'
        if len(x) > 1:
            svg += (
                '<polyline fill="none" stroke="#00768b" stroke-width="1.7" points="'
                + " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
                + '"/>'
            )
        if len(x) < 40:
            svg += "".join(f'<circle cx="{a}" cy="{b}" r="4" fill="#008098"/>' for a, b in points)
        svg += (
            text(100, 315, f"{x.min():.4g}")
            + text(740, 315, f"{x.max():.4g}")
            + text(14, 90, f"{y.max():.4g}")
            + text(14, 285, f"{y.min():.4g}")
        )
    else:
        svg += text(260, 170, "No detected power", 20)
    return svg + "</svg>"


def heatmap(d):
    # Render a real STFT with identical frequency order to the NPZ.
    import struct
    import zlib

    z = np.clip((d["stft_db"][0, ::-1] + 80) / 80, 0, 1)
    rgb = np.stack([z**1.8, np.sin(z * 1.7), 0.15 + 0.7 * np.sin(z * 3.1)], axis=-1)
    h, w = z.shape

    def chunk(t, p):
        return struct.pack(">I", len(p)) + t + p + struct.pack(">I", zlib.crc32(t + p))

    data = b"".join(b"\0" + row.tobytes() for row in (255 * rgb).astype("u1"))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )
