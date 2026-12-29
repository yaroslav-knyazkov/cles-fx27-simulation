"""Gains of C2 on a grid (runs/controller_airbrake/tune_c2.py), by the cost of eq. a_cost:

    J = mean over flights of w (apogee - target)^2 + lambda * total petal movement

w is 1 above the target and `low_factor` below it: the brakes cannot raise the apogee, so ending too
low is the worse error. Only flights that the petals can bring to the target count: the others
have a large error whatever the gains are.
"""

import numpy as np

from utils.controller_airbrake.closed_loop import cached_setup, draw_sample, fly, fly_uncontrolled
from utils.flight.parallel import run_jobs


def is_reachable(setup: dict, sample: dict) -> bool:
    """Above the target with closed petals, below it with fully open ones."""
    free = fly_uncontrolled(setup, sample)
    return free["apogee_full_brake_m"] <= setup["target"] <= free["apogee_m"]


def _reachable_job(job: tuple) -> bool:
    arguments, index = job
    setup = cached_setup(arguments)
    return is_reachable(setup, draw_sample(setup, index))


def reachable_samples(
    arguments: dict, count: int, first: int, workers: int, largest: int = 1500
) -> list[int]:
    """The first `count` reachable samples from number `first` on (fewer if they are rare)."""
    chosen, step = [], 100
    for start in range(first, first + largest, step):
        indices = range(start, start + step)
        reachable = run_jobs(_reachable_job, [(arguments, i) for i in indices], workers, 10)
        chosen += [i for i, yes in zip(indices, reachable, strict=True) if yes]
        if len(chosen) >= count:
            break
    return chosen[:count]


def _gains_job(job: tuple) -> list[tuple[float, float]]:
    """(error m, petal movement) of one flight with every pair of gains."""
    arguments, gains, index = job
    setup = cached_setup(arguments)
    sample = draw_sample(setup, index)
    before = {name: setup["settings"][name] for name in ["k_p_factor", "k_d_factor"]}
    results = []
    for k_p, k_d in gains:
        setup["settings"] |= {"k_p_factor": k_p, "k_d_factor": k_d}
        setup.pop("laws", None)  # a controller with the new gains
        flight = fly(setup, "C2", sample)
        results.append((flight["error_m"], flight["petal_movement"]))
    setup["settings"] |= before
    setup.pop("laws", None)
    return results


def fly_gains(arguments: dict, gains: list[tuple], samples: list[int], workers: int) -> np.ndarray:
    """Array (sample, pair of gains, [error m, petal movement])."""
    return np.array(run_jobs(_gains_job, [(arguments, gains, i) for i in samples], workers))


def cost(flown: np.ndarray, weight: float, low_factor: float = 1.0) -> np.ndarray:
    """J of every pair of gains, from flights (sample, pair, [error, movement])."""
    error, movement = flown[..., 0], flown[..., 1]
    counted = np.where(error < 0.0, low_factor, 1.0) * error**2
    return (counted + weight * movement).mean(axis=0)


def cost_rows(
    flown: np.ndarray, gains: list[tuple], weight: float, low_factor: float
) -> list[dict]:
    """One row per pair of gains."""
    costs = cost(flown, weight, low_factor)
    error, movement = flown[..., 0], flown[..., 1]
    return [
        {
            "low_factor": low_factor,
            "k_p_factor": k_p,
            "k_d_factor_s": k_d,
            "flights": error.shape[0],
            "J_m2": float(costs[i]),
            "mean_error_m": float(error[:, i].mean()),
            "e95_m": float(np.percentile(np.abs(error[:, i]), 95)),
            "petal_movement": float(movement[:, i].mean()),
        }
        for i, (k_p, k_d) in enumerate(gains)
    ]
