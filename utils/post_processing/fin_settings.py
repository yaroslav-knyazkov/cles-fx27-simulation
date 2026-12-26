"""The settings of the fin sizing (config/design/fins.toml) and its acceptance criterion."""

import math
import tomllib
from pathlib import Path

from utils.paths import CONFIG

SETTINGS_FILE = CONFIG / "design" / "fins.toml"
# Every table and key of the settings file; anything else is a typing error.
SETTINGS_KEYS = {
    "criterion": {
        "min_static_margin_cal",
        "max_static_margin_cal",
        "incidence_deg",
        "min_incidence_margin_cal",
        "min_damping_ratio",
        "max_damping_ratio",
        "max_angle_of_attack_deg",
        "min_flutter_margin",
    },
    "window": {"speed_cutoff"},
    "material": {"density", "shear_modulus"},
    "wind": {"speed", "gust", "gust_height", "gust_ramp", "settle_angle_deg"},
    "grid": {"semispan", "root_chord", "refine", "max_step"},
}
AXIS_KEYS = {"lower", "upper", "step"}
VARIANT_KEYS = {"name", "taper", "thickness", "sweep_deg"}  # sweep_deg may be left out
# (failure, value, limit of [criterion], the value must not be below (True) or above the limit)
CHECKS = (
    ("margin_low", "margin_min_cal", "min_static_margin_cal", True),
    ("margin_high", "margin_max_cal", "max_static_margin_cal", False),
    ("incidence_low", "margin_incidence_min_cal", "min_incidence_margin_cal", True),
    ("damping_low", "damping_min", "min_damping_ratio", True),
    ("damping_high", "damping_max", "max_damping_ratio", False),
    ("alpha", "alpha_max_deg", "max_angle_of_attack_deg", False),
    ("flutter", "flutter_margin", "min_flutter_margin", True),
)


def acceptance(values: dict, limits: dict) -> list[str]:
    """The criteria a design fails; a value that is not there is not checked.

    THE place to change the methodology: values of a design in, names of failures out.
    """
    failed = []
    for failure, key, limit, lower in CHECKS:
        if key not in values:
            continue
        value = values[key]
        # A missing number (unstable rocket) fails a lower limit.
        if (not value >= limits[limit]) if lower else value > limits[limit]:
            failed.append(failure)
    return failed


def load_settings(path: Path = SETTINGS_FILE) -> dict:
    with path.open("rb") as file:
        settings = tomllib.load(file)
    _check_all_keys(path, settings)
    _check_values(path, settings)
    return settings


def _check_keys(path: Path, where: str, table: dict, wanted: set, optional: set = frozenset()):
    unknown, missing = set(table) - wanted, wanted - set(table) - set(optional)
    if unknown or missing:
        raise ValueError(f"{path}: {where}: unknown {sorted(unknown)}, missing {sorted(missing)}")


def _check_all_keys(path: Path, settings: dict) -> None:
    _check_keys(path, "tables", settings, {*SETTINGS_KEYS, "variant"}, {"variant"})
    for name, keys in SETTINGS_KEYS.items():
        _check_keys(path, f"[{name}]", settings[name], keys)
    for name in ["semispan", "root_chord"]:
        _check_keys(path, f"grid {name}", settings["grid"][name], AXIS_KEYS)
    for variant in settings.get("variant", []):
        _check_keys(path, "[[variant]]", variant, VARIANT_KEYS, {"sweep_deg"})


def _check_values(path: Path, settings: dict) -> None:
    limits, grid = settings["criterion"], settings["grid"]
    if not isinstance(grid["refine"], int):
        raise ValueError(f"{path}: refine must be a whole number, got {grid['refine']}")
    if not (math.isfinite(settings["wind"]["gust"]) and settings["wind"]["gust"] >= 0):
        raise ValueError(f"{path}: gust must not be negative")
    if not limits["incidence_deg"] < 90:
        raise ValueError(f"{path}: incidence_deg must be below 90")
    positive = {
        **limits,
        **settings["material"],
        "speed_cutoff": settings["window"]["speed_cutoff"],
        "refine": grid["refine"],
        "max_step": grid["max_step"],
        "gust_height": settings["wind"]["gust_height"],
        "gust_ramp": settings["wind"]["gust_ramp"],
        "settle_angle_deg": settings["wind"]["settle_angle_deg"],
    }
    for name, value in positive.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{path}: {name} must be > 0, got {value}")
    for low, high in [
        ("min_static_margin_cal", "max_static_margin_cal"),
        ("min_damping_ratio", "max_damping_ratio"),
    ]:
        if not limits[low] < limits[high]:
            raise ValueError(f"{path}: {low} must be below {high}")
    for name in ["semispan", "root_chord"]:
        axis = grid[name]
        if not (0 < axis["lower"] < axis["upper"] and axis["step"] > 0):
            raise ValueError(f"{path}: grid {name} needs 0 < lower < upper and step > 0")
    if not settings.get("variant"):
        raise ValueError(f"{path}: at least one [[variant]] is needed")
    for variant in settings["variant"]:
        if not (variant["taper"] >= 0 and variant["thickness"] > 0):
            raise ValueError(f"{path}: variant {variant}: taper >= 0 and thickness > 0")
