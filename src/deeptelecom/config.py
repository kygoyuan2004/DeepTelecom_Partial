"""Public contract. Only the caller may grant local file access."""

from __future__ import annotations

import json
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from struct import pack, unpack
from typing import Annotated, Literal

import yaml
from pydantic import Field, PrivateAttr, model_serializer

from .base import Strict
from .ris_config import RISPanel
from .uav import UAV, Trajectory, validate_uav
from .weather import WeatherConfig

CITY_MAX_HZ = {"munich": 40e9, "etoile": 60e9, "florence": 60e9}
Vec3 = Annotated[
    list[Annotated[float, Field(ge=-100000, le=100000)]], Field(min_length=3, max_length=3)
]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,39}$")]
Power = Annotated[float, Field(ge=-100, le=70)]
ROOMS = ("room", "blocked", "reflector")
CITIES = ("munich", "etoile", "florence")


class CityAntenna(Strict):
    rows: int = Field(ge=1, le=16)
    columns: int = Field(ge=1, le=16)
    pattern: Literal["iso", "dipole", "hw_dipole", "tr38901"]
    polarization: Literal["V", "H", "VH", "cross"]

    @property
    def ports(self):
        return self.rows * self.columns * (2 if self.polarization in ("VH", "cross") else 1)


class CityStation(Strict):
    name: Name
    position_m: Vec3
    power_dbm: Power
    azimuth_deg: float | None = Field(default=None, ge=-360, le=360)
    downtilt_deg: float = Field(default=0, ge=-90, le=90)
    look_at_m: Vec3 | None = None


class CityReceiver(Strict):
    type: Literal["pedestrian", "uav", "vehicle"] = "pedestrian"
    mode: Literal["points", "route"] = "route"
    positions_m: list[Vec3] | None = Field(default=None, min_length=1, max_length=100000)
    waypoints_m: list[Vec3] | None = Field(default=None, min_length=1, max_length=100000)
    speed_m_s: float | None = Field(default=None, ge=1e-5, le=1000)
    sample_every_s: float | None = Field(default=None, ge=1e-6, le=86400)
    antenna: CityAntenna


class CityRadio(Strict):
    frequency_ghz: float = Field(ge=1, le=100)
    bandwidth_mhz: float = Field(gt=0, le=2000)


class CityAnalysis(Strict):
    """Derive per-ray weather and frequency responses from a verified Generate run."""

    schema_id: Literal["deeptelecom-city-analysis-v1"] = "deeptelecom-city-analysis-v1"
    subcarriers: int = Field(default=1, ge=1, le=1024)
    offsets_hz: list[float] | None = Field(default=None, min_length=1, max_length=1024)
    scenarios: dict[Name, WeatherConfig] = Field(
        default_factory=dict,
        max_length=7,
        description="Additional named weather settings after the mandatory raw reference",
    )


class CityScene(Strict):
    name: Literal["etoile", "munich", "florence"]


class CityRISPlan(Strict):
    """Shared static panel and per-position controller over a verified city analysis."""

    schema_id: Literal["deeptelecom-city-ris-v1"] = "deeptelecom-city-ris-v1"
    ris: RISPanel
    scenario: Name = "raw"
    control: Literal["configured", "optimal", "band_power"] = "configured"
    update_every: int = Field(default=1, ge=1, le=256)
    latency_frames: int = Field(default=0, ge=0, le=255)
    aperture_factor: int = Field(default=1, ge=1, le=8)


class CityMapAnalysis(Strict):
    """Full-reuse link budget for one verified, unweathered Sionna radio map."""

    schema_id: Literal["deeptelecom-city-map-v1"] = "deeptelecom-city-map-v1"
    thermal_temperature_k: float = Field(default=290.0, ge=1, le=1000)
    noise_figure_db: float = Field(default=0.0, ge=0, le=100)
    min_power_dbm: float = Field(default=-90, ge=-300, le=100)
    min_sinr_db: float = Field(default=0.0, ge=-200, le=200)
    disabled: list[Name] = Field(default_factory=list, max_length=15)
    power_dbm: dict[Name, Power] = Field(default_factory=dict, max_length=16)


class CityMaterial(Strict):
    scattering_coefficient: float = Field(default=0, ge=0, le=1)
    relative_permittivity: float = Field(ge=1, le=100)
    conductivity_s_m: float = Field(ge=0, le=1e8)


class CityTracing(Strict):
    max_depth: int = Field(ge=0, le=8)
    rays: int = Field(ge=1, le=1000000)
    los: bool
    specular_reflection: bool
    diffuse_reflection: bool
    refraction: bool
    diffraction: bool


class CityCoverage(Strict):
    cell_m: float = Field(ge=1, le=2000)
    rays: int = Field(ge=1, le=10000000)


class CityOutput(Strict):
    folder: str = Field(default="deeptelecom_out", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
    coverage_map: CityCoverage | None = None


class OfficialConfig(Strict):
    """Accepted city export from the DeepTelecom Generate page. No filesystem access."""

    scene: CityScene
    radio: CityRadio
    base_stations: list[CityStation] = Field(min_length=1, max_length=16)
    base_station_antenna: CityAntenna
    receiver: CityReceiver
    propagation: CityTracing
    materials: dict[Annotated[str, Field(pattern=r"^[A-Za-z0-9_ .-]{1,80}$")], CityMaterial] = (
        Field(default_factory=dict, max_length=64)
    )
    seed: int = Field(default=1, ge=0, le=2**31 - 1)
    cpu_threads: int = Field(default=1, ge=1, le=32)
    output: CityOutput = Field(default_factory=CityOutput)
    _raw: bytes | None = PrivateAttr(default=None)


class MaterialSpec(Strict):
    schema_id: Literal["materials-v1"] = "materials-v1"
    category: Name = "slab"
    relative_permittivity: float = Field(default=4, ge=1, le=100)
    conductivity_s_m: float = Field(default=0.5, ge=0, le=100)
    thickness_m: float = Field(default=0.3, gt=0, le=10)
    min_hz: float = Field(default=1e9, ge=1e9)
    max_hz: float = Field(default=100e9, le=100e9)
    source: str = Field(default="synthetic uniform slab", min_length=1, max_length=120)
    uncertainty: str = "unmeasured"
    calibrated: Literal[False] = False


class Surface(Strict):
    name: Name
    corners_m: list[Vec3] = Field(
        min_length=2,
        max_length=2,
        description="Lower/upper corners with exactly one equal coordinate",
    )
    material: MaterialSpec | None = None


class SceneSpec(Strict):
    id: Literal["room", "blocked", "reflector", "outdoor", "munich", "etoile", "florence", "local"]
    version: Literal["1"] = "1"
    frame: Literal["xyz-z-up"] = "xyz-z-up"
    unit: Literal["m"] = "m"
    material: MaterialSpec | None = None
    bounds_m: list[Vec3] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Room bounds, lower xyz then upper xyz in m",
    )
    screen_x_m: float | None = None
    surfaces: list[Surface] = Field(
        default=[], max_length=64, description="Finite axis-aligned panels in procedural scenes"
    )
    asset_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class RadioConfig(Strict):
    frequency_hz: float = Field(ge=1e9, le=100e9)
    bandwidth_hz: float = Field(default=20e6, gt=0, le=1e9)
    sample_rate_hz: float = Field(default=20e6, gt=0, le=2e9)
    power_dbm: Power = 30
    subcarriers: int = Field(default=1, ge=1, le=1024)
    offsets_hz: list[float] | None = Field(default=None, max_length=1024)


class Transmitter(Strict):
    name: Name
    position_m: Vec3
    orientation_rad: Vec3 = [0, 0, 0]
    velocity_m_s: Vec3 = [0, 0, 0]
    power_dbm: Power | None = None


class Receiver(Strict):
    name: Name
    position_m: Vec3
    orientation_rad: Vec3 = [0, 0, 0]
    velocity_m_s: Vec3 = [0, 0, 0]
    associated_tx: Name | None = None


BaseStation = Transmitter
UserEquipment = Receiver


class AntennaArray(Strict):
    rows: int = Field(default=1, ge=1, le=16)
    columns: int = Field(default=1, ge=1, le=16)
    vertical_spacing_lambda: float = Field(default=0.5, gt=0, le=4)
    horizontal_spacing_lambda: float = Field(default=0.5, gt=0, le=4)
    pattern: Literal["iso", "dipole", "hw_dipole", "tr38901"] = "iso"
    polarization: Literal["V", "H"] = "V"
    synthetic_array: bool = True


class PropagationConfig(Strict):
    schema_id: Literal["propagation-v1"] = "propagation-v1"
    los: bool = True
    specular: bool = False
    diffuse: bool = False
    refraction: bool = False
    diffraction: bool = False
    vegetation: bool = False
    dynamic_blockage: bool = False


class SolverConfig(Strict):
    backend: Literal["sionna", "point", "ris"] = "sionna"
    samples: int = Field(default=10000, ge=1, le=1000000)
    max_depth: int = Field(default=1, ge=0, le=4)
    max_paths: int = Field(
        default=64,
        ge=1,
        le=1_000_000,
        description="RT candidate paths shared by all receivers at one source. Output is independently bounded to 4096 paths per link.",
    )
    device: Literal["auto", "cpu", "gpu"] = "auto"

    deterministic: bool = Field(False, description="Sionna deterministic candidate generation")

    @model_serializer(mode="wrap")
    def _compatible(self, handler):
        data = handler(self)
        if not self.deterministic:
            data.pop("deterministic", None)
        return data

    @property
    def padded_paths(self):
        return min(self.max_paths, 4096)


MODES = {
    "sionna": ["paths", "cir", "cfr", "pdp", "power", "coverage"],
    "point": ["trajectory", "echo", "stft"],
    "ris": ["ris", "coverage"],
}


class SimulationConfig(Strict):
    schema_id: Literal["deeptelecom-config-v1"] = "deeptelecom-config-v1"
    scene: SceneSpec
    radio: RadioConfig
    transmitters: list[Transmitter] = Field(min_length=1, max_length=16)
    receivers: list[Receiver] = Field(default=[], max_length=256)
    antenna: AntennaArray = AntennaArray()
    rx_antenna: AntennaArray | None = Field(
        default=None, description="RX array. Defaults to the transmit array."
    )
    companions: list[UAV] = Field(
        default=[], max_length=7, description="Additional coherent point targets, same clock."
    )

    @property
    def rx_array(self) -> AntennaArray:
        return self.rx_antenna or self.antenna

    solver: SolverConfig = SolverConfig()
    propagation: PropagationConfig = PropagationConfig()
    uav: UAV | None = None
    ris: RISPanel | None = None
    weather: WeatherConfig = WeatherConfig()
    seed: int = Field(default=42, ge=0, le=2147483647)
    outputs: list[
        Literal[
            "paths",
            "cir",
            "cfr",
            "pdp",
            "power",
            "coverage",
            "trajectory",
            "echo",
            "stft",
            "ris",
            "figures",
            "metadata",
        ]
    ] = Field(min_length=1)
    _original: bytes | None = PrivateAttr(default=None)
    _format: str = PrivateAttr(default="json")


class Motion(Strict):
    trajectory: Trajectory | None = None
    rpy_rad: Vec3 = [0, 0, 0]
    rpy_rate_rad_s: Vec3 = [0, 0, 0]


class MobilityPlan(Strict):
    schema_id: Literal["deeptelecom-mobility-v1"] = "deeptelecom-mobility-v1"
    frames: int = Field(ge=1, le=256)
    rate_hz: float = Field(gt=0, le=1e6)
    carriers_hz: list[float] | None = Field(default=None, min_length=1, max_length=64)
    nodes: dict[Name, Motion] = Field(default={}, max_length=272)
    panel: Motion | None = None
    control: Literal["configured", "optimal", "band_power"] = "configured"
    update_every: int = Field(default=1, ge=1, le=256)
    latency_frames: int = Field(default=0, ge=0, le=255)


class IQSource(Strict):
    """Bounded signal input. Bind approved local files explicitly, never open a path in a plan."""

    format: Literal["mat", "npy", "npz", "csv", "bin", "iq"]
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    sha256_samples: str = Field(pattern=r"^[a-f0-9]{64}$")
    payload_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    sample_rate_hz: float = Field(gt=0, le=2e9)
    center_frequency_hz: float | None = Field(None, gt=0)
    source_samples: int = Field(ge=1, le=4_194_304)
    payload_c64_le: str = Field(
        min_length=12,
        max_length=90000,
        description="Consumed complex64 prefix in canonical base64, I then Q. Keep bound configs private.",
    )


class SignalConfig(Strict):
    """One static Sionna RT solve, simultaneous waveform propagation and coded recovery."""

    schema_id: Literal["deeptelecom-signal-v1"] = "deeptelecom-signal-v1"
    channel: SimulationConfig
    waveforms: dict[Name, IQSource] = Field(default={}, max_length=4)
    payload_samples: int = Field(256, ge=8, le=8192)
    pilot_length: Literal[16, 32, 64, 128, 256, 512, 1024] = 128
    pilot_seed: int = Field(91, ge=0, le=2147483647)
    waveform_seed: int = Field(42, ge=0, le=2147483647)
    noise_seed: int = Field(20261227, ge=0, le=2147483647)
    noise_std: float = Field(
        1e-7, ge=0, le=1e3, description="Circular complex AWGN RMS in sqrt(mW)"
    )
    delay_limit: int = Field(
        32,
        ge=1,
        le=128,
        description="Maximum supported causal delay including the interpolation kernel, in samples",
    )
    guard_samples: int | None = Field(None, ge=0, le=256)
    kernel: Literal["linear", "sinc"] = "sinc"
    half_width: int = Field(12, ge=2, le=48)
    _original: bytes | None = PrivateAttr(default=None)
    _format: str = PrivateAttr(default="json")


class RadarConfig(Strict):
    """A reciprocal channel at every target scatterer, on the flight slow-time grid."""

    _original: bytes | None = PrivateAttr(default=None)
    _format: str = PrivateAttr(default="json")
    schema_id: Literal["deeptelecom-radar-v1"] = "deeptelecom-radar-v1"
    flight: SimulationConfig = Field(
        description="Single-target point request for the kinematics and reference sites"
    )
    scene: SceneSpec
    rt: SolverConfig = SolverConfig(backend="sionna", device="cpu", samples=30000, max_paths=4096)
    propagation: PropagationConfig = PropagationConfig(specular=True)
    start: int = Field(0, ge=0, lt=16384)
    frames: int = Field(64, ge=1, le=2048)
    group_frames: int = Field(
        4, ge=1, le=32, description="Consecutive independent receiver sets per RT call"
    )
    multistatic: bool = False
    blade_phase_rad: list[list[Annotated[float, Field(ge=-6.284, le=6.284)]]] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Additional phase per rotor and blade, in radians",
    )
    scatterer_weights: list[Annotated[float, Field(ge=0, le=100)]] | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description="Optional linear field weights ordered by body, rotor, blade, radius",
    )
    per_station: bool = Field(
        False, description="Evaluate each station in an independent RT call within each time block."
    )
    website_velocity_m_s: list[Vec3] | None = Field(
        None,
        min_length=1,
        max_length=2048,
        description="Body velocities over the selected website window. Use separate float32 rounding for body and rotor terms.",
    )
    website_data_sha256: str | None = Field(
        None,
        pattern="^[0-9a-f]{64}$",
        description="Optional source identifier for a data-only website export. Does not authenticate source",
    )

    @model_serializer(mode="wrap")
    def _compatible(self, handler):
        # Preserve the signed request bytes of existing radar-v1 simulations.
        data = handler(self)
        if not self.per_station:
            data.pop("per_station", None)
        if self.website_velocity_m_s is None:
            data.pop("website_velocity_m_s", None)
        return data


class JointConfig(Strict):
    """One scene, one clock and distinct downlink/monostatic observations."""

    _original: bytes | None = PrivateAttr(default=None)
    _format: str = PrivateAttr(default="json")
    schema_id: Literal["deeptelecom-joint-v1"] = "deeptelecom-joint-v1"
    link: SimulationConfig = Field(
        description="RIS link containing the shared scene, BS, UE and radio"
    )
    motion: MobilityPlan
    uav: UAV
    companions: list[UAV] = Field(default=[], max_length=7)
    radar_rate_hz: float = Field(gt=0, le=2e9)
    rt: SolverConfig | None = Field(
        default=None,
        description="Add Sionna specular paths to the spherical direct, programmable and target fields",
    )
    scatter: bool = Field(
        default=True, description="Include BS-to-UAV-to-UE scattering in downlink"
    )
    aperture_factor: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Integration samples per dimension per physical RIS command",
    )
    point_rcs_m2: dict[Name, Annotated[float, Field(gt=0, le=1e6)]] = Field(
        default={},
        description="Single isotropic body only. Defaults to the legacy uncalibrated point weights",
    )
    air_receivers: dict[Name, Name] = Field(
        default={},
        description="Optional UE-to-airframe bindings. The on-board UE excludes that airframe's self-scattering",
    )
    noise_dbm: float | None = Field(
        default=None,
        ge=-250,
        le=50,
        description="Complex Gaussian noise per RX port and subcarrier. Null disables noise",
    )
    symbols_per_frame: int = Field(default=1, ge=1, le=64)
    pilots: int = Field(
        default=0,
        ge=0,
        le=32,
        description="Leading orthogonal QPSK pilot symbols per frame. Zero or a power of two.",
    )
    multistatic: bool = Field(
        default=False,
        description="Also save every transmitting and receiving station pair in a common phase reference.",
    )
    radar_panel: bool = Field(
        default=False,
        description="Couple the held panel program to the two radar legs and the target-scattered field.",
    )


def capabilities() -> dict:
    try:
        rt = version("sionna-rt")
    except PackageNotFoundError:
        rt = None
    return {
        "schema": "deeptelecom-config-v1",
        "city_max_hz": CITY_MAX_HZ,
        "outputs": MODES,
        "official": {
            "scenes": list(CITIES),
            "format": "config.json or Generate ZIP",
            "rt": ["los", "specular_reflection", "diffuse_reflection", "refraction", "diffraction"],
            "coverage": True,
            "analysis": ["weather", "cir", "cfr", "pdp", "radio_map", "sinr", "ris"],
            "uav_import": ["inspect", "free-space-point", "joint", "joint-city", "radar-config"],
        },
        "signal": {
            "schema": "deeptelecom-signal-v1",
            "backend": "sionna",
            "pilot": "scrambled orthogonal codes",
            "kernel": ["linear", "sinc"],
            "waveform_sources": ["qpsk", "bound IQ"],
            "synchronization": "known",
        },
        "radar": {
            "schema": "deeptelecom-radar-v1",
            "paths": ["los", "specular"],
            "reciprocal": True,
            "multistatic": True,
        },
        "joint": {
            "schema": "deeptelecom-joint-v1",
            "ris": True,
            "radar": "monostatic or multistatic",
            "ris_radar": True,
            "pilot_symbols": "orthogonal QPSK",
            "cities": list(CITIES),
            "mesh_replay": "saved finite segment decisions, optional Sionna recheck",
            "scatter": "bistatic",
            "rt": "specular only",
            "clock": "integer radar samples per channel frame",
        },
        "sionna_rt": rt,
        "required_rt": "2.2.1",
        "scenes": list(ROOMS + CITIES) + ["outdoor", "local (CLI only)"],
        "unsupported_scope": "standalone config-v1. See official and joint for other profiles",
        "unsupported": [
            "diffuse",
            "refraction",
            "diffraction",
            "vegetation",
            "dynamic_blockage",
            "non-synthetic RT arrays",
            "calibration claims",
        ],
        "auto_device": "LLVM CPU",
    }


def validate(config: SimulationConfig, *, local_scene=None, execution=False) -> dict:
    """Revalidate even mutated models. No RT runtime import for preflight."""
    c = SimulationConfig.model_validate(config.model_dump())
    s, a, r, p = c.solver, c.antenna, c.radio, c.propagation
    b = s.backend
    n = len(c.transmitters)
    ports = a.rows * a.columns
    rx_ports = c.rx_array.rows * c.rx_array.columns
    pairs = n * len(c.receivers)
    if len(set(c.outputs)) != len(c.outputs) or set(c.outputs) - set(MODES[b]) - {
        "figures",
        "metadata",
    }:
        raise ValueError("outputs incompatible with backend")
    nodes = c.transmitters + c.receivers
    if len({u.name for u in nodes}) != len(nodes):
        raise ValueError("duplicate node name")
    if any(
        rx.associated_tx and rx.associated_tx not in [t.name for t in c.transmitters]
        for rx in c.receivers
    ):
        raise ValueError("unknown transmitter association")
    if any(
        math.dist(tx.position_m, rx.position_m) < 0.001
        for tx in c.transmitters
        for rx in c.receivers
    ):
        raise ValueError("coincident TX/RX")
    if any(math.hypot(*u.velocity_m_s) > 500 for u in nodes):
        raise ValueError("velocity outside budget")
    if r.bandwidth_hz > r.frequency_hz * 0.25 or (
        b != "point" and r.sample_rate_hz < r.bandwidth_hz
    ):
        raise ValueError("invalid radio bandwidth or sample_rate_hz")
    if r.offsets_hz is not None and (
        len(set(r.offsets_hz)) != r.subcarriers
        or len(r.offsets_hz) != r.subcarriers
        or any(abs(t) > r.bandwidth_hz / 2 for t in r.offsets_hz)
    ):
        raise ValueError("offsets_hz must match occupied band and subcarrier count")
    if (
        (b == "sionna" and not (a.synthetic_array and c.rx_array.synthetic_array))
        or p.diffuse
        or p.refraction
        or p.diffraction
        or p.vegetation
        or p.dynamic_blockage
    ):
        raise ValueError("unsupported mechanism or array")
    if c.companions and b != "point":
        raise ValueError("companions require a point simulation")
    if (c.uav is not None) != (b == "point") or (c.ris is not None) != (b == "ris"):
        raise ValueError("backend and UAV/RIS object mismatch")
    sid = c.scene.id
    if (sid == "local") != (local_scene is not None) or (sid == "local") != (
        c.scene.asset_sha256 is not None
    ):
        raise ValueError("local assets require CLI approval and pinned digest")
    if local_scene is not None and c.scene.asset_sha256 != local_scene.digest:
        raise ValueError("stale scene")
    if (
        sid in CITIES
        and max(r.frequency_hz, unpack("f", pack("f", r.frequency_hz))[0]) > CITY_MAX_HZ[sid]
    ):
        raise ValueError("frequency exceeds ITU material limit at RT float32 precision")
    mat = c.scene.material
    if mat and (
        not (sid in ROOMS or (sid == "outdoor" and c.scene.surfaces))
        or not mat.min_hz <= r.frequency_hz <= mat.max_hz
    ):
        raise ValueError("scene material or frequency unsupported")
    from .layout import check_layout

    check_layout(c)
    if b == "sionna":
        if p.los and s.max_paths < len(c.receivers):
            raise ValueError("max_paths per source smaller than receiver count")
        if (
            not pairs
            or not (p.los or p.specular)
            or (p.specular and (not s.max_depth or (sid == "outdoor" and not c.scene.surfaces)))
        ):
            raise ValueError("no receiver or incompatible propagation")
        if (
            n * max(s.samples, s.max_paths) * (1 + s.max_depth) > 5000000
            or pairs * ports * rx_ports * max(r.subcarriers, s.padded_paths) > 2000000
            or pairs * r.subcarriers * s.padded_paths > 4000000
        ):
            raise ValueError("resource budget exceeded")
        if execution and capabilities()["sionna_rt"] != "2.2.1":
            raise ValueError("install deeptelecom[rt] with sionna-rt 2.2.1")
    else:
        if (sid != "outdoor" and not (b == "ris" and sid in ("room", "blocked"))) or p.specular:
            raise ValueError(
                "point requires outdoor, RIS requires outdoor, room or blocked. Both exclude specular rays"
            )
        if a.polarization != c.rx_array.polarization:
            raise ValueError("scalar backends require matching single polarization")
        if (
            s.device == "gpu"
            or s.deterministic
            or (s.samples, s.max_paths, s.max_depth) != (10000, 64, 1)
        ):
            raise ValueError("ray solver options unsupported")
        if b == "point":
            if not p.los or c.receivers or r.subcarriers != 1 or r.offsets_hz is not None:
                raise ValueError("monostatic point echo requires LOS, TX sites only and carrier")
            validate_uav(c)
        else:
            from .ris import validate_panel

            validate_panel(c)
    return {
        "backend": b,
        "links": pairs or n,
        "ports": ports,
        "rx_ports": rx_ports,
        "rays": s.samples * n if b == "sionna" else 0,
        "physical_validation": "unvalidated",
    }


def unique(pairs):
    out = {}
    for key, val in pairs:
        if not isinstance(key, str) or key in out:
            raise ValueError(f"duplicate or non-string key {key!r}")
        out[key] = val
    return out


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return unique(self.construct_pairs(node, deep))

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML aliases disabled")
        return super().compose_node(parent, index)


def parse(raw: bytes, fmt: str) -> SimulationConfig:
    if len(raw) > 2_000_000:
        raise ValueError("configuration larger than 2 MB")
    buf = raw.decode("utf-8-sig")
    obj = json.loads(buf, object_pairs_hook=unique) if fmt == "json" else yaml.load(buf, Loader)
    cfg = SimulationConfig.model_validate(obj)
    cfg._original = raw
    cfg._format = fmt
    return cfg


def load_config(path: str | Path) -> SimulationConfig:
    f = Path(path)
    return parse(f.read_bytes(), "json" if f.suffix.lower() == ".json" else "yaml")
