"""Choose the gains of C2 on a grid by the cost of eq. a_cost (utils/controller_airbrake/tuning.py).

One pair of relative gains (utils/controller_airbrake/controllers.py) is chosen for all the cases
given, with the noisy sensors of config/controllers/default.toml. The flights are Monte Carlo
samples from FIRST_SAMPLE on, so they are not the ones the controller run is judged on.

Run from the project folder:
    python -m runs.controller_airbrake.tune_c2 cs1 cs2a cs2b [--flights N]
Writes output/tune_c2.csv. Put the chosen factors into config/controllers/*.toml by hand.
"""

import argparse

from utils.case.load_case import read_toml
from utils.controller_airbrake import error_table, tuning
from utils.output.results import write_table
from utils.paths import OUTPUT

K_P_FACTORS = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
K_D_FACTORS = [-0.5, 0.0, 0.5]  # s
FIRST_SAMPLE = 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--flights", type=int, default=10, help="per case and pair of gains")
    options = parser.parse_args()

    gains = [(k_p, k_d) for k_p in K_P_FACTORS for k_d in K_D_FACTORS]
    samples = range(FIRST_SAMPLE, FIRST_SAMPLE + options.flights)
    weight = read_toml("controllers", "default")["cost_lambda"]
    rows = tuning.costs(options.cases, gains, samples, weight)

    OUTPUT.mkdir(exist_ok=True)
    write_table(OUTPUT / "tune_c2.csv", rows)
    error_table.print_rows(sorted(rows, key=lambda row: row["J"]), digits=4)


if __name__ == "__main__":
    main()
