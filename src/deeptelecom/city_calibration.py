"""Pair power measurements with verified Generate city rows, in metre/second units."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from .base import Strict
from .bundle import canonical, digest, hash_file, read
from .city_channel import load_city_channel
from .official import _metrics, load_official, load_official_data

Hash = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
Port = Annotated[int, Field(ge=0)]
Label = Annotated[str, Field(min_length=1, max_length=128)]
_BASIS = ("incoherent_mean", "coherent_full_power")


class CityReference(Strict, frozen=True):
    metadata_sha256: Hash
    channels_sha256: Hash
    scene: Label
    station: Label
    station_power_dbm: float
    carrier_hz: float = Field(gt=0)
    power_basis: Literal["incoherent_mean", "coherent_full_power"]
    tx_port: Port | None = None
    rx_port: Port | None = None
    offset_hz: float = 0.0
    weather_sha256: Hash | None = None
    weather_data_sha256: Hash | None = None
    scenario: Label | None = None

    @model_validator(mode="after")
    def check(self):
        if (
            len({v is None for v in (self.scenario, self.weather_sha256, self.weather_data_sha256)})
            != 1
        ):
            raise ValueError("city weather analysis and scenario must be paired")
        if self.power_basis == "incoherent_mean":
            if self.tx_port is not None or self.rx_port is not None or self.offset_hz:
                raise ValueError("incoherent mean covers all ports and has no tone offset")
        elif self.tx_port is None or self.rx_port is None:
            raise ValueError("coherent power requires explicit tx and rx ports")
        if self.offset_hz and self.weather_sha256 is None:
            raise ValueError("a nonzero offset requires a verified channel analysis")
        return self


@dataclass(frozen=True)
class _Link:
    ref: CityReference
    positions: np.ndarray
    station_m: np.ndarray
    times: np.ndarray | None
    nominal: np.ndarray
    linked: np.ndarray


def _link(
    path,
    *,
    station,
    power_basis,
    tx_port=None,
    rx_port=None,
    offset_hz=0.0,
    weather=None,
    scenario=None,
    expected_sha256=None,
    expected_weather_sha256=None,
):
    root = Path(path)
    if (weather is None) != (scenario is None) or (
        weather is None and expected_weather_sha256 is not None
    ):
        raise ValueError("city weather path and scenario must be supplied together")
    metadata = root / "metadata.json"
    key = hash_file(metadata)
    if expected_sha256 is not None and key != expected_sha256:
        raise ValueError("unexpected city metadata digest")
    city = load_official(root)
    meta = read(metadata)
    names = [b.name for b in city.base_stations]
    if names.count(station) != 1:
        raise ValueError("unknown or ambiguous base station name")
    t = names.index(station)
    bs = city.base_stations[t]
    weather_key = weather_data = None
    if weather is not None:
        marker = Path(weather) / "channel.json"
        weather_key = hash_file(marker)
        if expected_weather_sha256 is not None and expected_weather_sha256 != weather_key:
            raise ValueError("unexpected city weather digest")
        record = read(marker)
        if (
            not isinstance(record, dict)
            or record.get("parent_sha256") != key
            or not isinstance(record.get("scenarios"), list)
            or record["scenarios"].count(scenario) != 1
            or "data_sha256" not in record
        ):
            raise ValueError("weather parent or scenario mismatch")
        weather_data = record["data_sha256"]
    ref = CityReference(
        metadata_sha256=key,
        channels_sha256=meta["files_sha256"]["channels.npz"],
        scene=city.scene.name,
        station=station,
        station_power_dbm=bs.power_dbm,
        carrier_hz=city.radio.frequency_ghz * 1e9,
        power_basis=power_basis,
        tx_port=tx_port,
        rx_port=rx_port,
        offset_hz=offset_hz,
        weather_sha256=weather_key,
        weather_data_sha256=weather_data,
        scenario=scenario,
    )
    if weather is None:
        src = load_official_data(root, expected_sha256=key)["channels.npz"]
        rx = src["position_m"]
        linked = src["linked"][:, t].copy()
        fields = src["a"]
        mean = src["received_power_dbm"][:, t]
    else:
        src = load_city_channel(root, weather, expected_sha256=key)
        if weather_key != hash_file(marker) or float(src["tx_power_dbm"][t]) != bs.power_dbm:
            raise ValueError("weather analysis or station power changed")
        idx = record["scenarios"].index(scenario)
        rx = src["rx_m"]
        # Preserve the original detector threshold even for tiny nonzero raw rays.
        live = _metrics(src["a_raw"][:, :, t : t + 1], np.asarray([bs.power_dbm]))["linked"][:, 0]
        linked = live & src["detected"][idx, :, t]
        fields = src["cir"][idx]
        mean = src["power_dbm"][idx, :, t]
    if key != hash_file(metadata):
        raise ValueError("city record changed during verification")
    if power_basis == "incoherent_mean":
        nominal = mean
    else:
        if tx_port >= fields.shape[3] or rx_port >= fields.shape[1]:
            raise ValueError("port outside city antenna array")
        if weather is None:
            h = fields[:, rx_port, t, tx_port].sum(axis=-1, dtype=np.complex128)
            with np.errstate(divide="ignore"):
                nominal = bs.power_dbm + 20.0 * np.log10(abs(h))
        else:
            found = np.flatnonzero(src["offsets_hz"] == offset_hz)
            if len(found) != 1:
                raise ValueError("missing or ambiguous analysis offset")
            nominal = src["coherent_power_dbm"][idx, :, rx_port, t, tx_port, int(found[0])]
    linked &= np.isfinite(nominal)
    times = None
    if city.receiver.mode == "route":
        times = np.arange(len(rx)) * city.receiver.sample_every_s
    return _Link(ref, rx, np.asarray(bs.position_m), times, nominal, linked)


def _row(link, index, reading):
    from .calibration import PowerRow

    if type(index) is not int or not 1 <= index <= len(link.positions):
        raise ValueError("receiver number outside the one-based city grid")
    i = index - 1
    if not link.linked[i]:
        raise ValueError(f"no usable link at receiver {index}, select only detected rows")
    point = link.positions[i]
    # A return to an earlier location never becomes a new holdout site.
    key = digest(canonical(np.rint(point * 1000).astype(np.int64).tolist()))
    return PowerRow(
        sample_id=f"rx{index}",
        site_id=key,
        environment=link.ref.scene,
        time_s=None if link.times is None else float(link.times[i]),
        receiver_m=point.tolist(),
        distance_m=float(np.linalg.norm(point - link.station_m)),
        nominal_dbm=float(link.nominal[i]),
        measured_dbm=reading,
    )


_HEADER = [
    "receiver",
    "base_station",
    "x_m",
    "y_m",
    "z_m",
    "time_s",
    "condition_sha256",
    "measured_dbm",
]


def _condition(campaign):
    return digest(canonical(campaign.model_dump()))


def write_template(survey, path):
    """Produce an empty measurement column with the exact receiver/condition keys."""
    path = Path(path)
    if survey.campaign.city is None or survey.rows[0].measured_dbm is not None:
        raise ValueError("template requires an unlabelled city survey")
    marker = _condition(survey.campaign)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_HEADER)
        for r in survey.rows:
            writer.writerow(
                [
                    int(r.sample_id.removeprefix("rx")),
                    survey.campaign.city.station,
                    *r.receiver_m,
                    r.time_s,
                    marker,
                    None,
                ]
            )


def _measured(path, link, campaign):
    marker = _condition(campaign)
    readings = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, []) != _HEADER:
            raise ValueError("use the city measurement template and its original header")
        for line in rows:
            if len(line) != len(_HEADER):
                raise ValueError("malformed city measurement")
            index = int(line[0])
            if index in readings or line[1] != link.ref.station or line[6] != marker:
                raise ValueError("duplicate receiver or wrong station or measurement condition")
            row = _row(link, index, float(line[-1]))
            xyz = np.array(line[2:5], float)
            if not np.allclose(xyz, row.receiver_m, rtol=0.0, atol=1e-3):
                raise ValueError("receiver position mismatch in metres")
            if (row.time_s is None and line[5]) or (
                row.time_s is not None
                and not math.isclose(float(line[5]), row.time_s, rel_tol=0.0, abs_tol=1e-9)
            ):
                raise ValueError("receiver time mismatch in seconds")
            readings[index] = row
    if not readings:
        raise ValueError("empty city observations")
    return [readings[i] for i in sorted(readings)]


def city_survey(
    path,
    *,
    campaign,
    source,
    station,
    power_basis,
    tx_port=None,
    rx_port=None,
    offset_hz=0.0,
    weather=None,
    scenario=None,
    receivers=None,
    readings=None,
    expected_sha256=None,
    expected_weather_sha256=None,
):
    """Use one station. Receiver numbers match the one-based official summary."""
    from .calibration import Campaign, Survey

    if readings is not None and receivers is not None:
        raise ValueError("the measurement CSV already selects receivers")
    link = _link(
        path,
        station=station,
        power_basis=power_basis,
        tx_port=tx_port,
        rx_port=rx_port,
        offset_hz=offset_hz,
        weather=weather,
        scenario=scenario,
        expected_sha256=expected_sha256,
        expected_weather_sha256=expected_weather_sha256,
    )
    setup = Campaign(
        name=campaign, source=source, frequency_hz=link.ref.carrier_hz + offset_hz, city=link.ref
    )
    if readings is None:
        indices = range(1, len(link.positions) + 1) if receivers is None else receivers
        rows = [_row(link, i, None) for i in indices]
    else:
        try:
            rows = _measured(readings, link, setup)
        except csv.Error as exc:
            raise ValueError("malformed CSV") from exc
    return Survey(campaign=setup, rows=rows)


def verify_surveys(path, weather, campaign, surveys):
    ref = campaign.city
    link = _link(
        path,
        station=ref.station,
        power_basis=ref.power_basis,
        tx_port=ref.tx_port,
        rx_port=ref.rx_port,
        offset_hz=ref.offset_hz,
        weather=weather,
        scenario=ref.scenario,
        expected_sha256=ref.metadata_sha256,
        expected_weather_sha256=ref.weather_sha256,
    )
    if ref != link.ref:
        raise ValueError("station, power or city reference changed")
    for survey in surveys:
        if survey is None:
            continue
        if survey.campaign != campaign:
            raise ValueError("wrong city measurement campaign")
        for row in survey.rows:
            expected = _row(link, int(row.sample_id.removeprefix("rx")), row.measured_dbm)
            if row != expected:
                raise ValueError("city nominal power, receiver or time was modified")


def add_city_arguments(p):
    p.add_argument("path", type=Path)
    p.add_argument("--campaign", required=True)
    p.add_argument("--source", choices=("synthetic", "measured"), required=True)
    p.add_argument("--station", required=True, help="exact base station name")
    p.add_argument("--power-basis", choices=_BASIS, required=True)
    p.add_argument("--tx-port", type=int)
    p.add_argument("--rx-port", type=int)
    p.add_argument("--offset-hz", type=float, default=0.0)
    p.add_argument("--weather", type=Path)
    p.add_argument("--scenario")
    p.add_argument("--expect-sha256")
    p.add_argument("--expect-weather-sha256")
    p.add_argument("--receivers", nargs="+", type=int, help="one-based official receiver numbers")
    p.add_argument("--readings", type=Path)
    p.add_argument("--template", type=Path, help="new CSV to fill with aligned dBm labels")
    p.add_argument("--out", type=Path, required=True)


def import_city(args):
    if args.template and (args.readings or args.out.resolve() == args.template.resolve()):
        raise ValueError("template needs a distinct path and an unlabelled import")
    if args.out.exists():
        raise FileExistsError(args.out)
    sweep = city_survey(
        args.path,
        campaign=args.campaign,
        source=args.source,
        station=args.station,
        power_basis=args.power_basis,
        tx_port=args.tx_port,
        rx_port=args.rx_port,
        offset_hz=args.offset_hz,
        weather=args.weather,
        scenario=args.scenario,
        receivers=args.receivers,
        readings=args.readings,
        expected_sha256=args.expect_sha256,
        expected_weather_sha256=args.expect_weather_sha256,
    )
    if args.template:
        write_template(sweep, args.template)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(canonical(sweep.model_dump()) + b"\n")
    return dict(
        campaign=sweep.campaign.model_dump(),
        rows=len(sweep.rows),
        labels=args.readings is not None,
        physical_validation="unvalidated",
        output_sha256=hash_file(args.out),
    )
