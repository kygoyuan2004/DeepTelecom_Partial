"""Opt-in outdoor propagation and measurement settings for the UAV generator."""
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path

from .config import WeatherConfig
from .model import specific_attenuation


@dataclass(frozen=True)
class WeatherRun:
    weather: WeatherConfig
    outdoor: bool = False
    noise_power: float | None = None
    stft_reference_db: float | None = None

    def __post_init__(self):
        if type(self.outdoor) is not bool or (self.weather.enabled and not self.outdoor):
            raise ValueError("UAV weather requires explicit outdoor=true and no penetrations")
        for key in ("noise_power", "stft_reference_db"):
            value = getattr(self, key)
            if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
                raise ValueError(f"{key} must be a finite number")
        if self.noise_power is not None and self.noise_power < 0:
            raise ValueError("noise_power must be non-negative")
        if any(type(x) not in (int, float, bool, str) for x in asdict(self.weather).values()):
            raise ValueError("Use one scalar weather condition per generated dataset")

    @classmethod
    def read(cls, path, simulation):
        params = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(params, dict) or not isinstance(params.get("weather"), dict):
            raise ValueError("Expected a JSON object with a weather block")
        fields = params.pop("weather")
        if "enabled" not in fields:
            raise ValueError("A weather file must specify weather.enabled")
        fields.setdefault("polarization_tilt_deg", 90.)  # Generator ports are V/V.
        cfg = WeatherConfig(**fields)
        if not cfg.enabled:
            # A clear control can still request the same receiver as a rainy run.
            if params.get("noise_power") is None and params.get("stft_reference_db") is None:
                return None
            return cls(cfg, **params)
        if "outdoor" not in params:
            raise ValueError("UAV weather requires explicit outdoor=true")
        if simulation.get("rt_refraction", False):
            raise ValueError("Outdoor weather cannot infer exposure for refracted paths")
        specific_attenuation(simulation["carrier_frequency_hz"], cfg)
        return cls(cfg, **params)

    @property
    def noise_mode(self):
        if self.noise_power is None:
            return "fixed_snr"
        return "noiseless" if self.noise_power == 0 else "fixed_power"

    def metadata(self):
        standards = ["P.676-13", "P.838-3", "P.840-9"] if self.weather.enabled else []
        return json.dumps(dict(**asdict(self), noise_mode=self.noise_mode, standards=standards),
                          sort_keys=True, allow_nan=False)


def check_output(root, cfg, resume, snapshot_override):
    """Check before opening CSV/JSONL. A resumed root must have one experiment definition."""
    db = root / "database"
    marker = db / "weather.json"
    settings = cfg.get("weather_run")
    if settings is None:
        if marker.exists():
            raise ValueError("Existing weather output requires the same --weather-config")
        # A missing marker must not let a plain run overwrite a weather CSV.
        if (db / "metadata.csv").is_file():
            with (db / "metadata.csv").open(encoding="utf8", newline="") as stream:
                if "weather_json" in next(csv.reader(stream), []):
                    raise ValueError("Missing weather.json for a weather dataset")
        return
    simulation = {k: v for k, v in cfg.items() if k not in ("weather_run", "samples_per_class")}
    # Custom scenes can move. A changed file at an unchanged path must not pass.
    for field in ("scene_xml_path", "calibrated_materials_json"):
        if simulation.get(field):
            path = Path(simulation[field])
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            simulation[field] = {"name": path.name, "sha256": digest}
    signature = dict(simulation=simulation,
                     snapshots=snapshot_override or cfg["num_snapshots"],
                     propagation=json.loads(settings.metadata()))
    if marker.exists():
        if not resume or json.loads(marker.read_text(encoding="utf8")) != signature:
            raise ValueError("Choose a new --root or resume with identical weather, noise and RT settings")
    else:
        if (db/"metadata.csv").exists() or (db/"manifest.jsonl").exists() or any(root.glob("tensors/*/*.npz")):
            raise ValueError("Choose an empty --root for a new weather dataset")
        db.mkdir(parents=True, exist_ok=True)
        with marker.open("x", encoding="utf8") as stream:
            json.dump(signature, stream, indent=2, allow_nan=False)


def restore_weather_rows(root, rows, settings):
    """Verify completed samples before rewriting any output. Read only NPZ metadata."""
    import numpy as np

    manifest = root / "database/manifest.jsonl"
    saved = {}
    if manifest.is_file():
        with manifest.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["sample_id"]
                if key in saved:
                    raise ValueError(f"Duplicate manifest entry for {key}")
                saved[key] = row

    if not rows and any(root.glob("tensors/*/*.npz")):
        raise ValueError("Missing or empty metadata CSV for existing weather tensors")
    expected = json.loads(settings.metadata())
    restored = []
    seen = set()
    for record in rows:
        key = record["sample_id"]
        if key in seen:
            raise ValueError(f"Duplicate metadata CSV entry for {key}")
        seen.add(key)
        path = (root / record["tensor_path"].replace("\\", "/")).resolve()
        if not path.is_relative_to((root / "tensors").resolve()) or not path.is_file():
            raise ValueError(f"Missing or invalid tensor for {key}")
        with np.load(path, allow_pickle=False) as sample:
            row = json.loads(sample["metadata_json"].item())
        if not {"sample_id", "class_id", "num_snapshots", "tensor_path", "random_seed"} <= row.keys():
            raise ValueError(f"Incomplete tensor metadata for {key}")
        row["sample_elapsed_s"] = float(record["sample_elapsed_s"])

        # CSV is written first. JSONL may lack the last row or contain legacy strings.
        prior = saved.pop(key, None)
        for source in (record, row, prior):
            if source is not None and json.loads(source.get("weather_json", "null")) != expected:
                raise ValueError(f"Inconsistent weather metadata for {key}")
        for field, value in row.items():
            if field == "weather_json":
                continue
            text = "" if value is None else str(value)
            if record.get(field) != text:
                raise ValueError(f"Inconsistent CSV metadata for {key}: {field}")
            if prior is not None and (field not in prior or prior[field] not in (value, text, str(value))):
                raise ValueError(f"Inconsistent manifest metadata for {key}: {field}")
        restored.append(row)
    if saved:
        raise ValueError("Manifest contains samples missing from metadata CSV")
    return restored
