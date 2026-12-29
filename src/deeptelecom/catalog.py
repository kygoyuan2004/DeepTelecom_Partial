"""The public examples shipped in a wheel. Only named resources are readable."""

from importlib.resources import files
from pathlib import Path

from .config import parse
from .mobility import MobilityPlan, parse_plan

PRESETS = (
    "indoor",
    "blocked",
    "reflector",
    "outdoor",
    "city",
    "rt_layout",
    "uav",
    "uav_fleet",
    "ris",
    "ris_blocked",
    "ris_mimo",
    "ris_table",
    "ris_calibration",
    "ris_steer",
    "ris_flight",
    "ris_lut_base",
)
ANALYSIS = ("city_analysis", "city_map", "city_ris")
MOTION = ("motion/indoor", "motion/ris_fleet")


def _resource(name):
    if name not in (*PRESETS, *MOTION, *ANALYSIS, "radar", "signal", "signal_munich", "signal_multibase"):
        raise ValueError("unknown preset")
    return files("deeptelecom").joinpath("presets", *(name + ".yaml").split("/")).read_bytes()


def preset(name):
    """Load a new editable configuration, with a copy of its original YAML for provenance."""
    from .joint import JOINT_PRESETS, joint_preset

    if name in JOINT_PRESETS:
        return joint_preset(name)
    if name in ("signal", "signal_munich", "signal_multibase"):
        from .signals import parse_signal

        return parse_signal(_resource(name))
    if name == "radar":
        from .radar import parse_radar

        return parse_radar(_resource(name))
    if name not in PRESETS:
        raise ValueError("expected a simulation preset")
    return parse(_resource(name), "yaml")


def motion_preset(name) -> MobilityPlan:
    if name not in MOTION:
        raise ValueError("expected a motion preset")
    return parse_plan(_resource(name), False)


def export_preset(name, out):
    from .joint import JOINT_PRESETS, preset_bytes

    raw = preset_bytes(name) if name in JOINT_PRESETS else _resource(name)
    out = Path(out)
    if out.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("preset output must be YAML")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(raw)
    return {"preset": name, "saved": str(out)}
