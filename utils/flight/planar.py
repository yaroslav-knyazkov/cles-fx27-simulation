"""Settings of a 2D (planar) flight: the time step and the length of the flight.

The 2D model is the vertical plane of the rail: the rocket pitches, has an angle of attack and
turns into the wind with a delay. The wind across the plane is left out.
"""

import copy
import math
import warnings

import numpy as np
from rocket_physics import api
from rocket_physics.models.aerodynamics.openrocket.normal_force import MAX_MACH

MAX_STEP = 0.0125  # s (0.01 and 0.005 s give the same apogee)
STEP_LIMIT = 0.3  # the library refuses omega * step above this, omega the pitch oscillation
RESERVE = 1.3  # for Monte Carlo samples that fly faster than the nominal flight


def pitch_step(scenario: dict) -> float:
    """The longest time step that resolves the pitch oscillation. From a quick point-mass flight,
    with the CG and inertia at burnout, where the oscillation is fastest."""
    quick = copy.deepcopy(scenario) | {"dynamics": "point"}
    quick["integration"] = {"max_step": 0.05, "duration": 1.5 * scenario["motor"]["burn_time"]}
    history = api.flight_history(quick, api.run_simulation("flight", quick))
    rocket = scenario["rocket"]
    table = rocket["rigid_body"]["normal_force_table"]
    mach = np.minimum(np.ravel(history.mach), MAX_MACH)
    slope = np.interp(mach, table["mach"], table["c_n_alpha"])
    arm = np.interp(mach, table["mach"], table["x_cp"]) - rocket["cg_dry"]
    stiffness = np.ravel(history.dynamic_pressure) * rocket["reference_area"] * slope * arm
    omega = math.sqrt(max(float(np.nanmax(stiffness)), 0.0) / rocket["inertia_dry"]["pitch"])
    return min(MAX_STEP, STEP_LIMIT / (RESERVE * omega)) if omega > 0.0 else MAX_STEP


def ignore_tail_first() -> None:
    """After the apogee a rocket without a parachute falls tail first and the library warns about
    it. Those seconds are not used."""
    warnings.filterwarnings("ignore", message="the rocket flew tail-first")


def to_apogee(scenario: dict, max_step: float, point_apogee_time: float):
    """The nominal 2D flight up to just past the apogee: (scenario with that duration, result)."""
    ignore_tail_first()
    short = copy.deepcopy(scenario)
    short["integration"] = {
        "max_step": min(max_step, pitch_step(scenario)),
        "duration": 1.15 * point_apogee_time + 2.0,
    }
    result = api.run_simulation("flight", short)
    if result.metrics["apogee_time"] > short["integration"]["duration"] - 0.5:
        raise ValueError("the 2D flight is still climbing at the end: raise its duration")
    return short, result
