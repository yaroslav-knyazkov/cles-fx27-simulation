"""Read a case and the files it names into a scenario dict for `rocket_physics.api`.

A case (config/cases/<name>.toml) names a site, weather, rocket, motor and optionally an air
brake. SI units everywhere (m, kg, s, deg for angles).
"""

import copy
import tomllib
from pathlib import Path

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry

from common.aerodynamics import aero_selection

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"

# PLACEHOLDERS: the library requires these fields, the point-mass flight does not read them.
# They are NOT data about any rocket. Replace them before using the planar or 6-DOF models.
PLACEHOLDER_ROCKET = {
    "cg_dry": 0.8,  # m from the nose tip
    "inertia_dry": {"roll": 0.01, "pitch": 1.0, "yaw": 1.0},  # kg m^2
}
PLACEHOLDER_MOTOR = {
    # Only read with a reference_pressure (thrust correction) or power-on base drag: neither here.
    "nozzle_exit_area": 0.001,  # m^2
    "cg_offset": 0.0,  # m
    "inertia_contribution": 0.0,  # kg m^2
    "propellant_station": 1.5,  # m from the nose tip
}

# Settings every case shares.
GRAVITY = {
    "magnitude": {"name": "constant", "params": {"magnitude_m_s2": 9.80665}},
    "direction": {"name": "flat-earth"},
}
# No control: the open-loop law commands nothing.
NO_CONTROL = {"law": "open-loop", "sample_rate_hz": 10.0, "sensor": {"name": "ideal"}}


def read_toml(folder: str, name: str) -> dict:
    """config/<folder>/<name>.toml as a dict."""
    path = CONFIG / folder / f"{name}.toml"
    if not path.is_file():
        available = sorted(p.stem for p in (CONFIG / folder).glob("*.toml"))
        raise FileNotFoundError(f"no '{name}' in config/{folder}/; available: {available}")
    with path.open("rb") as file:
        return tomllib.load(file)


def get(table: dict, key: str, where: str):
    """table[key], with an error that says which file lacks which name."""
    if key not in table:
        raise KeyError(f"'{key}' is missing in {where}; it has: {sorted(table)}")
    return table[key]


def read_thrust_curve(path: Path) -> tuple[list[float], list[float]]:
    """A two-column CSV without header: time (s), thrust (N)."""
    if not path.is_file():
        raise FileNotFoundError(f"thrust curve not found: {path}")
    t, force = np.loadtxt(path, delimiter=",", unpack=True)
    return t.tolist(), force.tolist()


def load_case(name: str, model: str | None = None) -> dict:
    """The scenario dict (schema v2) of case `name`. `model` overrides the case's model."""
    case = read_toml("cases", name)
    where = f"config/cases/{name}.toml"
    rocket_name = get(case, "rocket", where)
    motor_name = get(case, "motor", where)
    rocket = read_toml("rockets", rocket_name)
    motor = read_toml("motors", motor_name)
    weather_name = get(case, "weather", where)
    weather = read_toml("weather", weather_name)
    rocket_file = f"config/rockets/{rocket_name}.toml"
    motor_file = f"config/motors/{motor_name}.toml"
    weather_file = f"config/weather/{weather_name}.toml"

    geometry = VehicleGeometry.model_validate(get(rocket, "geometry", rocket_file))
    t, force = read_thrust_curve(ROOT / get(motor, "curve", motor_file))

    scenario = {
        "schema_version": 2,
        "dynamics": model or get(case, "model", where),
        "seed": get(case, "seed", where),
        "rocket": {
            # The library has no motor case mass, so the case is part of the dry mass.
            "dry_mass": get(rocket, "dry_mass", rocket_file) + get(motor, "case_mass", motor_file),
            "reference_area": geometry.reference_area,
            "reference_diameter": geometry.reference_diameter,
            "length": geometry.total_length,
            "geometry": rocket["geometry"],
            "aero": aero_selection(rocket, geometry, rocket_file),
            **copy.deepcopy(PLACEHOLDER_ROCKET),
        },
        "motor": {
            "propellant_mass": get(motor, "propellant_mass", motor_file),
            "burn_time": get(motor, "burn_time", motor_file),
            "thrust_curve": {"kind": "samples", "t": t, "F": force},
            **PLACEHOLDER_MOTOR,
        },
        "site": read_toml("sites", get(case, "site", where)),
        "environment": {
            "atmosphere": get(weather, "atmosphere", weather_file),
            "wind": get(weather, "wind", weather_file),
            "gravity": copy.deepcopy(GRAVITY),
        },
        "control": copy.deepcopy(NO_CONTROL),
        "integration": get(case, "integration", where),
    }
    if "airbrake" in case:
        scenario["airbrake"] = read_toml("airbrakes", case["airbrake"])
    return scenario
