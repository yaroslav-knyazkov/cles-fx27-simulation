"""The air brake size that each Monte Carlo flight needs, with every drag model of sizing.py.

All models size the same flights. M0 of the linearised model is that of the nominal flight, the
same for every flight of a rocket. The coupled model converts with the Mach number at which that
flight opens its brakes.
"""

from dataclasses import dataclass

import numpy as np
from rocket_physics import api

from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake.sizing import MODELS, DragModel, required_area
from utils.flight import monte_carlo
from utils.flight.coast import Coast, flight_states
from utils.flight.opening import nominal_opening, state_at
from utils.flight.parallel import run_jobs

ON_TARGET = 30.0  # m, an apogee this far above the target still counts as on it


@dataclass
class NominalStart:
    """The nominal flight (its result and states) and the earliest moment the brake may open."""

    flight: object
    states: dict
    first: int  # index of that moment
    coast: Coast

    @property
    def state(self) -> tuple[float, float, float]:
        return state_at(self.states, self.first)

    @property
    def mach_0(self) -> float:
        return self.coast.mach(*self.state)

    def drags(self, c_b: float) -> list[DragModel]:
        return [DragModel(name, self.coast, self.mach_0, c_b) for name in MODELS]


def nominal_start(scenario: dict, rules: dict) -> NominalStart:
    short, flight = monte_carlo.to_apogee(scenario, max_step=0.01)
    states = flight_states(flight, short)
    first = nominal_opening(states, scenario["motor"]["burn_time"], rules)
    return NominalStart(flight, states, first, Coast(scenario))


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


def _size_sample(job: tuple) -> dict:
    """One row of `fly_samples`."""
    dispersed, index, burn_time, min_height, mach_0, target, area, c_b = job
    coast, state, free = sample_flight(dispersed, index, burn_time, min_height)
    if state is None:  # it never gets high enough to open: no brake, no need for one
        areas, braked = dict.fromkeys(MODELS, 0.0), free
    else:
        drags = {name: DragModel(name, coast, mach_0, c_b) for name in MODELS}
        areas = {name: required_area(drag, state, target)[1] for name, drag in drags.items()}
        braked = drags["split"].apogee(state, area * 1e-4 / coast.area)
    needed = {f"area_{name}_cm2": value for name, value in areas.items()}
    return {"sample": index, "apogee_free_m": free, **needed, "apogee_with_area_m": braked}


def fly_samples(
    scenario: dict,
    airframe_mass: float,
    rules: dict,
    target: float,
    samples: int,
    area: float,
    c_b: float,
    mach_0: float,
    workers: int = 1,
) -> dict:
    """For each sample: apogee without brake, the area it needs with each drag model (NaN: no
    size reaches the target), and its apogee with `area` (cm^2) fully open from the earliest
    moment (split model). mach_0: M0 of the linearised model."""
    short, _ = monte_carlo.to_apogee(scenario)
    dispersed = api.validate(add_uncertainties(short, airframe_mass))
    burn_time, min_height = scenario["motor"]["burn_time"], rules.get("min_height", 0.0)
    constant = (burn_time, min_height, mach_0, target, area, c_b)
    jobs = [(dispersed, index, *constant) for index in range(samples)]
    rows = run_jobs(_size_sample, jobs, workers, chunksize=10)
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def area_statistics(needed: np.ndarray) -> dict:
    """Percentiles of the needed areas. A flight that no area can help counts as infinite."""
    needed = np.where(np.isnan(needed), np.inf, needed)

    def percentile(q):  # "higher" keeps infinities valid: no interpolation between samples
        return float(np.percentile(needed, q, method="higher"))

    return {
        "share_no_brake": float((needed == 0.0).mean()),
        "share_unreachable": float(np.isinf(needed).mean()),
        "area_median_cm2": percentile(50),
        "area_p95_cm2": percentile(95),
        "area_p99_cm2": percentile(99),
        "area_max_cm2": float(needed.max()),
    }


def summary(flights: dict, target: float, area: float) -> dict:
    """Numbers over all samples, with the split model."""
    needed = flights["area_split_cm2"]
    error = flights["apogee_with_area_m"] - target
    # fully open: what is left for the flights that needed braking
    over = error[flights["apogee_free_m"] > target]
    return {
        "samples": needed.size,
        **area_statistics(needed),
        "area_used_cm2": area,
        "share_needs_more_than_used": float((~(needed <= area)).mean()),
        "share_over_target_by_30_m": float((error > ON_TARGET).mean()),
        "worst_over_target_m": float(max(error.max(), 0.0)),
        "full_open_error_mean_m": float(over.mean()) if over.size else 0.0,
        "full_open_error_min_m": float(over.min()) if over.size else 0.0,
        "full_open_error_max_m": float(over.max()) if over.size else 0.0,
    }
