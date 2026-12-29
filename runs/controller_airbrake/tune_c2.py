"""Choose the gains of C2 on a grid by the cost of eq. a_cost (utils/controller_airbrake/tuning.py).

The gains are relative (utils/controller_airbrake/controllers.py), so one pair can suit all
rockets. Flown with the noisy sensors of config/controllers/default.toml, on Monte Carlo samples
from FIRST_SAMPLE on, which the comparison of the laws does not use.

Run from the project folder:
    python -m runs.controller_airbrake.tune_c2 cs1 cs2a cs2b eu1 eu2 [--airbrake NAME] [--flights N]
        [--atmosphere flight] [--wind flight] [--low-factor 1 2 4]
Writes output/tune_c2_<airbrake>.csv. Put the chosen factors into config/controllers/ by hand.
"""

import argparse

import numpy as np

from utils.case.load_case import read_toml
from utils.controller_airbrake import error_table, tuning
from utils.flight.parallel import FEW_WORKERS
from utils.output.command import add_prediction_options
from utils.output.results import write_table
from utils.paths import OUTPUT

K_P_FACTORS = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0]
K_D_FACTORS = [-0.5, 0.0, 0.5, 1.0]  # s
FIRST_SAMPLE = 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--flights", type=int, default=50, help="reachable flights per case")
    parser.add_argument("--low-factor", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    add_prediction_options(parser)
    options = parser.parse_args()

    gains = [(k_p, k_d) for k_p in K_P_FACTORS for k_d in K_D_FACTORS]
    weight = read_toml("controllers", "default")["cost_lambda"]
    flown = {}
    for case in options.cases:
        arguments = {"case_name": case, "controller_name": "default", "model": "point"}
        arguments |= {
            name: getattr(options, name) for name in ["airbrake", "drag", "atmosphere", "wind"]
        }
        samples = tuning.reachable_samples(
            arguments, options.flights, FIRST_SAMPLE, options.workers
        )
        print(f"{case}: {len(samples)} reachable flights", flush=True)
        flown[case] = tuning.fly_gains(arguments, gains, samples, options.workers)

    rows = []
    for case, flights in [*flown.items(), ("all", np.concatenate(list(flown.values())))]:
        for factor in options.low_factor:
            found = tuning.cost_rows(flights, gains, weight, factor)
            rows += [{"case": case, **row} for row in found]
            best = min(found, key=lambda row: row["J_m2"])
            error_table.print_rows([{"case": case, **best}], digits=4)

    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"tune_c2_{options.airbrake or 'default'}.csv"
    write_table(path, rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
