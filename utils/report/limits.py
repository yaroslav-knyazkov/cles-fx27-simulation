"""Tasks 3.1 and 3.2: the brake area with a limited opening and with c_b(M), split drag model."""

import math

import numpy as np
from rocket_physics import api

from utils.case.load_case import airframe_mass, load_case, read_toml
from utils.case.target import target_apogee
from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake import sizing_study
from utils.controller_airbrake.sizing import DragModel, required_area
from utils.flight import monte_carlo
from utils.flight.brake import PETAL_AREA, blunt_body_cb
from utils.flight.coast import Coast
from utils.flight.parallel import run_jobs
from utils.report import flights as fl

C_B = 1.2
DESIGN_PRESSURE = 36170.0  # Pa, the petals hold it fully open (report)


def _blunt(mach: float) -> float:
    return float(blunt_body_cb(mach))


# name -> (c_b, limit of the opening in Pa). Areas are those of fully open petals.
VARIANTS = {
    "constant": (C_B, math.inf),
    "limited": (C_B, DESIGN_PRESSURE),
    "blunt_body": (_blunt, math.inf),
}


def areas(scenario: dict, state, target: float) -> dict[str, float]:
    """Required area (cm^2) of every variant from the state."""
    result = {}
    for name, (c_b, limit) in VARIANTS.items():
        coast = Coast(scenario, q_limit=limit)
        if name == "blunt_body":  # as an area: K = A_b / A, whatever the Mach number
            scale = DragModel("split", coast, 0.0, c_b).required_scale(state, target)
            result[name] = scale * coast.area * 1e4
        else:
            result[name] = required_area(DragModel("split", coast, 0.0, c_b), state, target)[1]
    return result


def strength_row(case: str, airbrake: str, factor: float, flown: dict) -> dict:
    """What petals can do that hold `factor` times the design force, with the matching limit."""
    error, helped = flown["C3_error_m"], fl.groups(flown)["reachable"]
    return {
        "case": case,
        "airbrake": airbrake,
        "factor": factor,
        "petal_holds_n": factor * DESIGN_PRESSURE * C_B * PETAL_AREA,
        "largest_petal_force_n": float(flown["C3_largest_petal_force_n"].max()),
        "flights": error.size,
        "reachable_flights": int(helped.sum()),
        **fl.errors(error),
        **{f"reachable_{name}": value for name, value in fl.errors(error[helped]).items()},
    }


def _job(job: tuple) -> dict:
    dispersed, index, burn_time, min_height, target = job
    _, state, free = sizing_study.sample_flight(dispersed, index, burn_time, min_height)
    if state is None:
        return dict.fromkeys(VARIANTS, 0.0) | {"apogee_free_m": free}
    scenario = api.monte_carlo_sample(dispersed, index).model_dump(mode="json")
    return areas(scenario, state, target) | {"apogee_free_m": free}


def size_case(case: str, samples: int, workers: int) -> tuple[list[dict], list[dict]]:
    """(one row per variant, the areas of every flight)."""
    rules, scenario = read_toml("cases", case)["airbrake_rules"], load_case(case, "point")
    target = target_apogee(case, "point")
    start = sizing_study.nominal_start(scenario, rules)
    nominal = areas(scenario, start.state, target)
    short, _ = monte_carlo.to_apogee(scenario)
    dispersed = api.validate(add_uncertainties(short, airframe_mass(case)))
    constant = (scenario["motor"]["burn_time"], rules.get("min_height", 0.0), target)
    flights = run_jobs(_job, [(dispersed, i, *constant) for i in range(samples)], workers, 10)
    rows = []
    for name in VARIANTS:
        needed = np.array([flight[name] for flight in flights])
        found = sizing_study.area_statistics(needed)
        rows.append(
            {
                "case": case,
                "variant": name,
                "target_m": target,
                "mach_at_opening": start.mach_0,
                "flights": samples,
                "area_nominal_cm2": nominal[name],
                "area_p95_cm2": found["area_p95_cm2"],
                "area_p99_cm2": found["area_p99_cm2"],
                "unreachable_flights": round(found["share_unreachable"] * samples),
            }
        )
    return rows, flights
