"""The air brake size that each Monte Carlo flight needs (split model)."""

import numpy as np
from rocket_physics import api

from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake.sizing import DragModel, required_area
from utils.flight import monte_carlo
from utils.flight.coast import Coast, flight_states
from utils.flight.opening import state_at

ON_TARGET = 30.0  # m, an apogee this far above the target still counts as on it


def sample_flight(scenario, index: int, burn_time: float, min_height: float):
    """Sample `index`: (its Coast, the state at the earliest opening moment or None, its apogee
    without brake).

    The library flies the powered part only; the predictor does the rest.
    """
    sample = api.monte_carlo_sample(scenario, index).model_dump(mode="json")
    sample["integration"]["duration"] = burn_time
    result = api.run_simulation("flight", sample)
    states = flight_states(result, sample)
    coast = Coast(sample)
    state = state_at(states, -1)
    if state[0] < min_height:  # coast on, brake closed, up to the minimum height
        path = coast.trajectory(*state)
        above = np.nonzero(path["h"] >= min_height)[0]
        if above.size == 0:
            return coast, None, float(path["h"][-1])
        state = state_at(path, int(above[0]))
    return coast, state, coast.apogee(*state)


def fly_samples(
    scenario: dict,
    airframe_mass: float,
    rules: dict,
    target: float,
    samples: int,
    area: float,
    c_b: float,
) -> dict:
    """For each sample: apogee without brake, the area it needs, and its apogee with `area`
    (cm^2) fully open from the earliest moment."""
    short, _ = monte_carlo.to_apogee(scenario)
    dispersed = api.validate(add_uncertainties(short, airframe_mass))
    burn_time, min_height = scenario["motor"]["burn_time"], rules.get("min_height", 0.0)
    columns = {"sample": [], "apogee_free_m": [], "area_needed_cm2": [], "apogee_with_area_m": []}
    for index in range(samples):
        coast, state, free = sample_flight(dispersed, index, burn_time, min_height)
        if state is None:
            needed, braked = 0.0, free
        else:
            drag = DragModel("split", coast, mach_0=0.0, c_b=c_b)
            needed = required_area(drag, state, target)[1]
            braked = drag.apogee(state, area * 1e-4 / coast.area)
        for column, value in zip(columns.values(), [index, free, needed, braked], strict=True):
            column.append(value)
    return {name: np.array(values) for name, values in columns.items()}


def summary(flights: dict, target: float, area: float) -> dict:
    """Numbers over all samples. An unreachable flight counts as needing an infinite area."""
    needed = np.where(np.isnan(flights["area_needed_cm2"]), np.inf, flights["area_needed_cm2"])

    def percentile(q):  # "higher" keeps infinities valid: no interpolation between samples
        return float(np.percentile(needed, q, method="higher"))

    error = flights["apogee_with_area_m"] - target
    # fully open: what is left for the flights that needed braking
    over = error[flights["apogee_free_m"] > target]
    return {
        "samples": needed.size,
        "share_no_brake": float((needed == 0.0).mean()),
        "share_unreachable": float(np.isinf(needed).mean()),
        "area_median_cm2": percentile(50),
        "area_p95_cm2": percentile(95),
        "area_p99_cm2": percentile(99),
        "area_max_cm2": float(needed.max()),
        "area_used_cm2": area,
        "share_needs_more_than_used": float((needed > area).mean()),
        "share_over_target_by_30_m": float((error > ON_TARGET).mean()),
        "worst_over_target_m": float(max(error.max(), 0.0)),
        "full_open_error_mean_m": float(over.mean()) if over.size else 0.0,
        "full_open_error_min_m": float(over.min()) if over.size else 0.0,
        "full_open_error_max_m": float(over.max()) if over.size else 0.0,
    }
