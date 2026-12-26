"""The cost of eq. a_cost for one pair of gains of C2 (runs/controller_airbrake/tune_c2.py).

    J = mean over flights of (apogee - target)^2 + lambda * total petal movement
"""

import numpy as np

from utils.controller_airbrake.closed_loop import cached_setup, fly_sample
from utils.flight.parallel import FEW_WORKERS, run_jobs


def _fly_with_gains(job: tuple) -> tuple[float, float]:
    """(error m, petal movement) of one flight."""
    case, k_p_factor, k_d_factor, index = job
    setup = cached_setup(case, "default")
    setup["settings"] |= {"k_p_factor": k_p_factor, "k_d_factor": k_d_factor}
    setup.pop("laws", None)  # a controller with the new gains
    flight = fly_sample(setup, ["C2"], index)["C2"]
    return flight["error_m"], flight["petal_movement"]


def costs(
    cases: list[str], gains: list[tuple[float, float]], samples: range, weight: float
) -> list[dict]:
    """One row per pair of gains, over all the cases and samples together."""
    jobs = [(case, *pair, index) for pair in gains for case in cases for index in samples]
    results = np.array(run_jobs(_fly_with_gains, jobs, FEW_WORKERS))
    rows = []
    for (k_p, k_d), flown in zip(gains, np.split(results, len(gains)), strict=True):
        error, movement = flown.T
        rows.append(
            {
                "k_p_factor": k_p,
                "k_d_factor": k_d,
                "J": float(np.mean(error**2 + weight * movement)),
                "mean_error_m": float(error.mean()),
                "rms_error_m": float(np.sqrt(np.mean(error**2))),
                "petal_movement": float(movement.mean()),
            }
        )
    return rows
