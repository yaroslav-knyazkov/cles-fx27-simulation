"""Choose the gains of C2 on a grid by the cost of eq. a_cost.

    J = mean over flights of (apogee - target)^2 + lambda * total petal movement

One pair of relative gains (see utils/controller_airbrake/controllers.py) is chosen for all the cases given, with
the noisy sensors of config/controllers/default.toml. The flights are Monte Carlo samples from
FIRST_SAMPLE on, so they are not the ones runs/controller_airbrake/controller.py is judged on.

Run from the project folder: python -m runs.controller_airbrake.tune_c2 cs1 cs2a cs2b [--flights N]
Writes output/tune_c2.csv. Put the chosen factors into config/controllers/*.toml by hand.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from utils.output.results import write_table
from utils.paths import OUTPUT
from runs.controller_airbrake import controller as run

K_P_FACTORS = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
K_D_FACTORS = [-0.5, 0.0, 0.5]  # s
FIRST_SAMPLE = 1000

_SETUPS = {}


def fly_one(job: tuple) -> tuple:
    """(job, error m, petal movement) of one flight with one pair of gains."""
    case, k_p_factor, k_d_factor, index = job
    if case not in _SETUPS:
        _SETUPS[case] = run.make_setup(case, "default")
    setup = _SETUPS[case]
    setup["settings"] |= {"k_p_factor": k_p_factor, "k_d_factor": k_d_factor}
    setup.pop("laws", None)  # a controller with the new gains
    flight = run.fly_sample(setup, ["C2"], index)["C2"]
    return job, flight["error_m"], flight["petal_movement"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--flights", type=int, default=10, help="per case and pair of gains")
    arguments = parser.parse_args()
    weight = run.read_toml("controllers", "default")["cost_lambda"]

    jobs = [
        (case, k_p, k_d, FIRST_SAMPLE + i)
        for case in arguments.cases
        for k_p in K_P_FACTORS
        for k_d in K_D_FACTORS
        for i in range(arguments.flights)
    ]
    with ProcessPoolExecutor(run.WORKERS) as pool:
        results = list(pool.map(fly_one, jobs))

    rows = []
    for k_p in K_P_FACTORS:
        for k_d in K_D_FACTORS:
            chosen = [(e, m) for (_, p, d, _), e, m in results if (p, d) == (k_p, k_d)]
            error, movement = np.array(chosen).T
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
    OUTPUT.mkdir(exist_ok=True)
    write_table(OUTPUT / "tune_c2.csv", rows)
    for row in sorted(rows, key=lambda row: row["J"]):
        print("  ".join(f"{name}={value:.4g}" for name, value in row.items()))


if __name__ == "__main__":
    main()
