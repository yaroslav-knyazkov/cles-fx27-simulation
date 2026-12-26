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
from common.mass_layout import rigid_body_fields
from common.normal_force import normal_force_table

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"

# The library requires these, but no model used here reads them (they matter only for a thrust
# correction with altitude or a power-on base drag). They are NOT data about any motor.
UNUSED_MOTOR_FIELDS = {
    "nozzle_exit_area": 0.001,  # m^2
    "cg_offset": 0.0,  # m
    "inertia_contribution": 0.0,  # kg m^2
}
MODELS = ["point", "planar"]  # point mass, 2D with rotation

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


def build_scenario(
    *,
    rocket: dict,
    motor: dict,
    site: dict,
    weather: dict,
    model: str,
    seed: int,
    integration: dict,
    rocket_file: str = "the rocket",
    motor_file: str = "the motor",
    weather_file: str = "the weather",
) -> dict:
    """The scenario dict (schema v2) from the tables of a rocket, motor, site and weather."""
    geometry = VehicleGeometry.model_validate(get(rocket, "geometry", rocket_file))
    t, force = read_thrust_curve(ROOT / get(motor, "curve", motor_file))
    for key in ["mass_layout", "dry_mass"]:
        get(rocket, key, rocket_file)
    # CG, inertia, damping and lift: only the 2D model reads them.
    rocket_body, motor_body = rigid_body_fields(rocket, motor)
    rocket_body["rigid_body"] |= {
        "normal_force": "table",
        "normal_force_table": normal_force_table(rocket["geometry"]),
    }

    return {
        "schema_version": 2,
        "dynamics": model,
        "seed": seed,
        "rocket": {
            # The library has no motor case mass, so the case is part of the dry mass.
            "dry_mass": get(rocket, "dry_mass", rocket_file) + get(motor, "case_mass", motor_file),
            "reference_area": geometry.reference_area,
            "reference_diameter": geometry.reference_diameter,
            "length": geometry.total_length,
            "geometry": rocket["geometry"],
            "aero": aero_selection(rocket, geometry, rocket_file),
            **rocket_body,
        },
        "motor": {
            "propellant_mass": get(motor, "propellant_mass", motor_file),
            "burn_time": get(motor, "burn_time", motor_file),
            "thrust_curve": {"kind": "samples", "t": t, "F": force},
            **UNUSED_MOTOR_FIELDS,
            **motor_body,
        },
        "site": site,
        "environment": {
            "atmosphere": get(weather, "atmosphere", weather_file),
            "wind": get(weather, "wind", weather_file),
            "gravity": copy.deepcopy(GRAVITY),
        },
        "control": copy.deepcopy(NO_CONTROL),
        "integration": integration,
    }


def load_case(name: str, model: str | None = None) -> dict:
    """The scenario dict of case `name`. `model` overrides the case's model."""
    case = read_toml("cases", name)
    where = f"config/cases/{name}.toml"
    rocket_name = get(case, "rocket", where)
    motor_name = get(case, "motor", where)
    weather_name = get(case, "weather", where)

    scenario = build_scenario(
        rocket=read_toml("rockets", rocket_name),
        motor=read_toml("motors", motor_name),
        site=read_toml("sites", get(case, "site", where)),
        weather=read_toml("weather", weather_name),
        model=model or get(case, "model", where),
        seed=get(case, "seed", where),
        integration=get(case, "integration", where),
        rocket_file=f"config/rockets/{rocket_name}.toml",
        motor_file=f"config/motors/{motor_name}.toml",
        weather_file=f"config/weather/{weather_name}.toml",
    )
    if "airbrake" in case:
        scenario["airbrake"] = airbrake_block(
            read_toml("airbrakes", case["airbrake"]),
            scenario["rocket"]["reference_area"],
            f"config/airbrakes/{case['airbrake']}.toml",
        )
    return scenario


def airbrake_block(brake: dict, reference_area: float, where: str = "the air brake") -> dict:
    """The library's `[airbrake]` table from a brake definition (config/airbrakes/<name>.toml).

    Its drag grows in proportion to the opening, the same at every Mach number, and is on the
    rocket's reference area: c_b * area_m2 / A fully open.
    """
    delta_cd = get(brake, "drag_coefficient", where) * get(brake, "area_m2", where) / reference_area
    return {
        "max_rate": get(brake, "max_rate", where),
        "max_extension": brake.get("max_extension", 1.0),
        "drag": {"name": "constant", "params": {"delta_cd": delta_cd}},
    }


def add_model_option(parser) -> None:
    """The --model option that every run has."""
    parser.add_argument(
        "--model", choices=MODELS, help="point mass or 2D with rotation (default: the case's)"
    )


def airframe_mass(name: str) -> float:
    """Airframe mass without motor (kg) of the rocket of case `name`."""
    return read_toml("rockets", read_toml("cases", name)["rocket"])["dry_mass"]
