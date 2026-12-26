"""One motor in the airframe of its type (runs/uncontrolled/motor_sweep.py)."""

import tomllib

import numpy as np
from rocket_physics import api

from utils.case.airframe import airframe, airframe_type
from utils.case.load_case import build_scenario, read_toml
from utils.flight import monte_carlo
from utils.paths import CONFIG

SEED = 2026
TARGETS = [3000.0, 9000.0]  # m above ground (EuRoC categories)


def euroc_motors() -> list[str]:
    """Names of the motors whose thrust curve is in data/motors/euroc/."""
    names = sorted(path.stem for path in (CONFIG / "motors").glob("*.toml"))
    return [n for n in names if "/euroc/" in read_toml("motors", n)["curve"]]


def sweep_scenario(name: str, model: str = "point") -> tuple[dict, dict, float]:
    """(scenario, motor, airframe mass) of one motor in its airframe."""
    motor = read_toml("motors", name)
    key = f"{airframe_type(motor)}_{motor['grains']}"
    with (CONFIG / "airframe_masses.toml").open("rb") as file:
        mass = tomllib.load(file)[key]
    scenario = build_scenario(
        rocket={"aero": "openrocket", "dry_mass": mass, **airframe(motor)},
        motor=motor,
        site=read_toml("sites", "euroc"),
        weather=read_toml("weather", "isa"),
        model=model,
        seed=SEED,
        integration={"max_step": monte_carlo.MC_MAX_STEP, "duration": 100.0},
    )
    return scenario, motor, mass


def nominal_row(scenario: dict, motor: dict) -> dict:
    """The motor and its flight without uncertainties, at full accuracy."""
    short, result = monte_carlo.to_apogee(scenario, max_step=0.01)
    history = api.flight_history(short, result)
    return {
        "motor": motor["designation"],
        "type": airframe_type(motor),
        "grains": motor["grains"],
        "length_m": round(scenario["rocket"]["length"], 3),
        "liftoff_mass_kg": round(scenario["rocket"]["dry_mass"] + motor["propellant_mass"], 2),
        "rail_exit_m_s": round(result.metrics["rail_exit_speed"], 1),
        "max_mach": round(float(np.max(history.mach)), 2),
        "apogee_m": round(result.metrics["apogee_agl"]),
    }


def monte_carlo_row(scenario: dict, airframe_mass: float, samples: int) -> dict:
    """Spread of the apogee and the share of flights above each target."""
    study = monte_carlo.run(scenario, airframe_mass, samples, max_step=monte_carlo.SWEEP_MAX_STEP)
    values = monte_carlo.apogees(study)
    return {
        "mc_mean_m": round(float(values.mean())),
        "mc_sigma_m": round(float(values.std(ddof=1))),
        **{f"share_above_{t:.0f}": round(float((values > t).mean()), 3) for t in TARGETS},
        "mc_samples": values.size,
    }
