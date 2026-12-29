"""Task 4: options that bring the uncontrolled CS2b below the 3000 m limit."""

import copy
import tomllib

import numpy as np
from rocket_physics import api
from scipy.optimize import brentq

from utils.case.airframe import airframe
from utils.case.load_case import airframe_mass, build_scenario, load_case, read_toml
from utils.case.uncertainty import add_uncertainties
from utils.flight import monte_carlo
from utils.flight.parallel import run_jobs
from utils.flight.plant import Plant
from utils.paths import CONFIG

CASE = "cs2b"
AIRFRAME_MASS = 6.225  # kg, before the extra mass in config/rockets/cs2b.toml
LARGEST_EXTRA_MASS = 10.0  # kg, end of the search


def motors() -> list[str]:
    """The Pro75 motors, the present one first, then by impulse."""
    present = read_toml("cases", CASE)["motor"]
    names = [path.stem for path in (CONFIG / "motors").glob("pro75-*.toml")]
    return sorted(names, key=lambda n: (n != present, read_toml("motors", n)["impulse"]))


def with_motor(name: str) -> tuple[dict, float, str]:
    """(scenario, airframe mass, what was done to the airframe). A motor no longer than the present
    one flies in the unchanged rocket. A longer one needs a longer tube: length from
    config/airframe.toml, mass from config/airframe_masses.toml."""
    case, motor = read_toml("cases", CASE), read_toml("motors", name)
    rocket = read_toml("rockets", case["rocket"]) | {"dry_mass": AIRFRAME_MASS}
    longest = read_toml("motors", case["motor"])["case_length"]
    change = "kept"
    if motor["case_length"] > longest:
        change = "longer tube"
        with (CONFIG / "airframe_masses.toml").open("rb") as file:
            mass = tomllib.load(file)[f"pro75_{motor['grains']}"]
        rocket = {"aero": rocket["aero"], "dry_mass": mass, **airframe(motor)}
    scenario = build_scenario(
        rocket=rocket,
        motor=motor,
        site=read_toml("sites", case["site"]),
        weather=read_toml("weather", case["weather"]),
        model="point",
        seed=case["seed"],
        integration=case["integration"],
    )
    return scenario, rocket["dry_mass"], change


def motor_row(name: str, samples: int, limit: float) -> dict:
    scenario, mass, change = with_motor(name)
    # The faster motors need the smaller step (utils/flight/monte_carlo.py).
    flights = monte_carlo.run(scenario, mass, samples, max_step=monte_carlo.SWEEP_MAX_STEP)
    apogees, motor = monte_carlo.apogees(flights), read_toml("motors", name)
    return {
        "motor": motor["designation"],
        "grains": motor["grains"],
        "impulse_ns": motor["impulse"],
        "airframe": change,
        "length_m": scenario["rocket"]["length"],
        "airframe_mass_kg": mass,
        "liftoff_mass_kg": scenario["rocket"]["dry_mass"] + motor["propellant_mass"],
        "flights": apogees.size,
        "mean_apogee_m": float(apogees.mean()),
        "std_m": float(apogees.std(ddof=1)),
        "share_above_limit": float((apogees > limit).mean()),
        "rail_exit_mean_m_s": float(np.mean(flights.metrics["rail_exit_speed"])),
        "rail_exit_lowest_m_s": float(np.min(flights.metrics["rail_exit_speed"])),
    }


def _fly_job(job: tuple) -> tuple[float, float]:
    dispersed, index, extra = job
    sample = api.monte_carlo_sample(dispersed, index).model_dump(mode="json")
    sample["rocket"]["dry_mass"] += extra
    flight = Plant(sample).fly()
    return flight["apogee"], flight["rail_exit_speed"]


def fly_with_extra_mass(extra: float, samples: int, workers: int) -> np.ndarray:
    """(apogee m, rail exit speed m/s) of the flights with the present motor and `extra` kg."""
    scenario = copy.deepcopy(load_case(CASE, "point"))
    scenario["rocket"]["dry_mass"] -= airframe_mass(CASE) - AIRFRAME_MASS
    dispersed = api.validate(add_uncertainties(scenario, AIRFRAME_MASS))
    return np.array(run_jobs(_fly_job, [(dispersed, i, extra) for i in range(samples)], workers, 20))


def extra_mass_rows(samples: int, limit: float, workers: int) -> list[dict]:
    """The extra mass for a mean at the limit, and for 95 %, 99 % and all of the flights below it."""
    known = {}

    def flights(extra: float) -> np.ndarray:
        if extra not in known:
            known[extra] = fly_with_extra_mass(extra, samples, workers)
        return known[extra]

    goals = {
        "mean at the limit": lambda apogees: apogees.mean(),
        "95 % of the flights below it": lambda apogees: np.percentile(apogees, 95),
        "99 % of the flights below it": lambda apogees: np.percentile(apogees, 99),
        "every flight below it": lambda apogees: apogees.max(),
    }
    rows = [_mass_row("no extra mass", 0.0, flights(0.0), limit)]
    for goal, value in goals.items():
        extra = brentq(
            lambda x, value=value: value(flights(x)[:, 0]) - limit,
            0.0, LARGEST_EXTRA_MASS, xtol=0.005,
        )  # fmt: skip
        rows.append(_mass_row(goal, extra, flights(extra), limit))
    return rows


def _mass_row(goal: str, extra: float, flown: np.ndarray, limit: float) -> dict:
    apogees, exit_speeds = flown.T
    return {
        "goal": goal,
        "extra_mass_kg": extra,
        "flights": apogees.size,
        "mean_apogee_m": float(apogees.mean()),
        "std_m": float(apogees.std(ddof=1)),
        "p95_m": float(np.percentile(apogees, 95)),
        "p99_m": float(np.percentile(apogees, 99)),
        "share_above_limit": float((apogees > limit).mean()),
        "rail_exit_mean_m_s": float(exit_speeds.mean()),
        "rail_exit_lowest_m_s": float(exit_speeds.min()),
    }
