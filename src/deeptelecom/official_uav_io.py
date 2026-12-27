"""Read only the data members of one website UAV package, without extraction."""

from __future__ import annotations

import csv
import io
import json
import re
import stat
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile, ZipFile

import numpy as np
import yaml
from pydantic import Field

from .base import Strict
from .config import Loader, unique
from .scenes import canonical, digest
from .uav.config import Position

N = 2048
RATE = 20_000
REVISION = "1baf5911f8e235c15593426c2ff06e6f033c634a"
DATA = {"stations.json", "run.json", "scenario.yaml", "positions.csv", "materials.json"}
Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Id = Annotated[str, Field(pattern=r"^BS-(?:0[1-9]|1[0-6])$")]
Model = Literal["linear", "etoile_bezier"]
Class = Literal["level_v0", "pitch30_v10", "pitch45_v10", "single_blade_v0"]
City = Literal["etoile", "florence", "munich"]
Coordinate = Annotated[float, Field(ge=-1e6, le=1e6)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Scene = Literal["sionna.rt.scene.etoile", "sionna.rt.scene.florence", "sionna.rt.scene.munich"]


class Run(Strict):
    class_id: Class
    sample_index: int = Field(ge=0, le=0)
    scene: Scene
    sionna_rt: Literal["2.0.1"]
    carrier_frequency_hz: float
    trajectory: Model
    scatterers: int = Field(ge=1, le=161)
    upstream: Literal["https://github.com/kygoyuan2004/DeepTelecom_Partial"]
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_sha256: dict[str, Hex] = Field(max_length=64)
    flight_path_m: list[Position] | None = Field(None, min_length=2, max_length=200)
    flight_path_piece: int | None = None
    flight_path_pieces: int | None = None
    materials_changed: list[str] | None = None
    station_id: Id | None = None
    bs_position_m: Position | None = None


class Scenario(Strict):
    scene_name: City
    scene_xml_path: Literal[""]
    scene_merge_shapes: bool
    scene_tx_name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    calibrated_materials_json: Literal["", "materials.json"]
    carrier_frequency_hz: float
    sampling_rate_hz: int = Field(ge=RATE, le=RATE)
    num_snapshots: int = Field(ge=N, le=N)
    rotor_frequency_hz: float = Field(gt=0, le=500)
    blade_radius_m: float = Field(gt=0, le=2)
    rotor_arm_length_m: float = Field(gt=0, le=2)
    num_uavs: int = Field(ge=1, le=1)
    num_rotors: int = Field(ge=4, le=4)
    num_blades_per_rotor: int = Field(ge=2, le=2)
    points_per_blade: int = Field(ge=1, le=20)
    stft_window_size: int = Field(ge=4, le=N)
    stft_overlap: int = Field(ge=0, lt=N)
    stft_nfft: int = Field(ge=4, le=4096)
    doppler_plot_min_hz: float
    doppler_plot_max_hz: float
    stft_dynamic_range_db: float = Field(gt=0)
    samples_per_class: int = Field(ge=1)
    random_seed: int = Field(ge=0, le=2147183647)
    bs_position_x: Coordinate
    bs_position_y: Coordinate
    bs_position_z: float = Field(ge=1, le=300)
    body_position_x: Coordinate
    body_position_y: Coordinate
    body_position_z: Coordinate
    body_trajectory_model: Model
    etoile_trajectory_speed_mode: Literal["class_speed"]
    etoile_trajectory_nominal_speed_m_s: float = Field(ge=0)
    etoile_start_fraction_min: Fraction
    etoile_start_fraction_max: Fraction
    etoile_control0_x_m: Coordinate
    etoile_control0_y_m: Coordinate
    etoile_control0_z_m: Coordinate
    etoile_control1_x_m: Coordinate
    etoile_control1_y_m: Coordinate
    etoile_control1_z_m: Coordinate
    etoile_control2_x_m: Coordinate
    etoile_control2_y_m: Coordinate
    etoile_control2_z_m: Coordinate
    etoile_control3_x_m: Coordinate
    etoile_control3_y_m: Coordinate
    etoile_control3_z_m: Coordinate
    rotor_frequency_jitter_fraction: Fraction
    blade_radius_jitter_fraction: Fraction
    noise_snr_min_db: float
    noise_snr_max_db: float
    position_jitter_m: float = Field(ge=0, le=10)
    scatterer_weight_jitter_fraction: Fraction
    rt_max_depth: int = Field(ge=0, le=4)
    rt_los: bool
    rt_specular_reflection: bool
    rt_diffuse_reflection: bool
    rt_diffraction: bool
    rt_edge_diffraction: bool
    rt_refraction: bool
    rt_synthetic_array: bool
    rt_cir_sampling_frequency_hz: float = Field(gt=0)
    rt_snapshot_stride: int = Field(gt=0)

    @property
    def controls(self):
        return np.asarray(
            [[getattr(self, f"etoile_control{i}_{axis}_m") for axis in "xyz"] for i in range(4)]
        )

    @property
    def position(self):
        return [self.bs_position_x, self.bs_position_y, self.bs_position_z]


class _Station(Strict):
    id: Id
    position_m: Position
    scenario: str


class _Index(Strict):
    scene: Scene
    mode: Literal["independent_monostatic"]
    preview_station: Id
    stations: list[_Station] = Field(min_length=2, max_length=16)


class _Surface(Strict):
    relative_permittivity: float = Field(gt=0)
    conductivity_s_per_m: float = Field(ge=0)


class Materials(Strict):
    source: str = Field(max_length=256)
    frequency_hz: float
    materials: dict[Literal["concrete", "brick", "marble", "metal", "wood"], _Surface] = Field(
        min_length=1, max_length=5
    )


class StationRun(Strict):
    id: Id
    run: Run
    scenario: Scenario
    materials: Materials | None


class OfficialUAV(Strict):
    """Normalized input to the compatibility layer. Scripts are never loaded."""

    stations: list[StationRun] = Field(min_length=1, max_length=16)
    preview_station: Id
    positions_m: list[Position] = Field(min_length=N, max_length=N)
    data_sha256: Hex

    @property
    def run(self):
        return self.stations[0].run

    @property
    def scenario(self):
        return self.stations[0].scenario


def _json(raw):
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)


def _yaml(raw):
    # Website YAML includes exponent literals such as 3.5e9. SafeLoader reads
    # these as strings. Accept only decimal scientific notation for numeric keys.
    d = yaml.load(raw.decode("utf-8-sig"), Loader=Loader)
    if not isinstance(d, dict):
        raise ValueError("expected flat scenario YAML")
    for key, val in d.items():
        if isinstance(val, str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", val):
            d[key] = float(val)
    return Scenario.model_validate(d)


def _csv(raw):
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if next(rows, []) != ["snapshot_index", "time_s", "x_m", "y_m", "z_m"]:
        raise ValueError("expected the UAV positions.csv header")
    xyz = []
    for n, row in enumerate(rows):
        if n >= N or len(row) != 5 or row[0] != str(n) or float(row[1]) != n / RATE:
            raise ValueError("unexpected snapshot index, clock or CSV width")
        xyz.append(list(map(float, row[2:])))
    if len(xyz) != N:
        raise ValueError("expected 2048 rows in positions.csv")
    return xyz


def _size(name):
    return 512_000 if name.endswith("positions.csv") else 64_000


def _directory(path):
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError("linked input directory")
    members = {}
    folders = [path] + list(path.glob("BS-*"))
    if len(folders) > 17:
        raise ValueError("too many station directories")
    for folder in folders:
        if (
            not folder.is_dir()
            or folder.is_symlink()
            or getattr(folder, "is_junction", lambda: False)()
            or (path != folder and not re.fullmatch(r"BS-(?:0[1-9]|1[0-6])", folder.name))
        ):
            raise ValueError("unexpected station directory")
        for key in DATA:
            file = folder / key
            if file.is_symlink() or (file.exists() and not file.is_file()):
                raise ValueError("expected regular UAV data files")
            if file.is_file():
                name = file.relative_to(path).as_posix()
                with file.open("rb") as src:
                    members[name] = src.read(_size(name) + 1)
    return members


def _zip(path):
    if path.stat().st_size > 24_000_000:
        raise ValueError("UAV ZIP exceeds size limit")
    members = {}
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) > 512 or len(set(n.casefold() for n in names)) != len(names):
            raise ValueError("too many or duplicate ZIP members")
        for f in archive.infolist():
            name = f.filename
            if (
                name != f.orig_filename
                or name.startswith("/")
                or "\\" in name
                or ":" in name
                or any(x in (".", "..", "") for x in name.rstrip("/").split("/"))
                or stat.S_ISLNK(f.external_attr >> 16)
            ):
                raise ValueError("unsafe UAV ZIP member name")
            if name.rsplit("/", 1)[-1].lower() not in DATA:
                continue
            if "/" in name and not re.fullmatch(r"BS-(?:0[1-9]|1[0-6])/[^/]+", name):
                raise ValueError("unexpected nested UAV data")
            if f.file_size > _size(name) or f.flag_bits & 1:
                raise ValueError("oversized or encrypted UAV member")
            with archive.open(f) as src:
                members[name] = src.read(_size(name) + 1)
    return members


def _decode(members):
    if any(len(data) > _size(name) for name, data in members.items()):
        raise ValueError("oversized UAV input")
    index = (
        _Index.model_validate(_json(members.pop("stations.json")))
        if "stations.json" in members
        else None
    )
    stations = []
    xyz = None
    for i in range(1, 1 + (len(index.stations) if index else 1)):
        name = f"BS-{i:02}"
        prefix = name + "/" if index else ""
        run = Run.model_validate(_json(members.pop(prefix + "run.json")))
        sc = _yaml(members.pop(prefix + "scenario.yaml"))
        points = _csv(members.pop(prefix + "positions.csv"))
        if xyz is None:
            xyz = points
        elif points != xyz:
            raise ValueError("stations do not share identical positions")
        if index:
            item = index.stations[i - 1]
            if (
                item.id != name
                or item.scenario != prefix + "scenario.yaml"
                or item.position_m != sc.position
                or index.scene != run.scene
                or run.station_id != name
            ):
                raise ValueError("station index does not match the exported files")
        elif run.station_id is not None:
            # Also accept an independently opened BS-XX subdirectory.
            name = run.station_id
        materials = (
            Materials.model_validate(_json(members.pop(prefix + "materials.json")))
            if sc.calibrated_materials_json
            else None
        )
        stations.append(StationRun(id=name, run=run, scenario=sc, materials=materials))
    if members:
        raise ValueError("unexpected station data")
    pack = OfficialUAV(
        stations=stations,
        preview_station=index.preview_station if index else stations[0].id,
        positions_m=xyz,
        data_sha256="0" * 64,
    )
    pack.data_sha256 = identity(pack)
    return pack


def identity(pack):
    return digest(canonical(pack.model_dump(exclude={"data_sha256"})))


def read_package(source):
    path = Path(source)
    if path.is_symlink() or not (path.is_dir() or path.is_file()):
        raise ValueError("expected a local UAV ZIP or data directory")
    try:
        return _decode(_directory(path) if path.is_dir() else _zip(path))
    except (
        KeyError,
        BadZipFile,
        NotImplementedError,
        EOFError,
        RecursionError,
        csv.Error,
        yaml.YAMLError,
    ) as exc:
        raise ValueError("malformed or incomplete UAV package") from exc
