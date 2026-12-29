"""Task 2.1 of the report: the gains of C2, from the tables of runs.controller_airbrake.tune_c2.

Run from the project folder, after tune_c2 with --airbrake one_set and with --airbrake two_sets:
    python -m runs.report.tuning
Writes output/report/2_1_tuning.csv, 2_1_common_gains.csv and the section 2.1 of results.md.
"""

from utils.paths import OUTPUT
from utils.report import document, tuning
from utils.report.document import fixed, markdown_table, rocket_name
from utils.report.flights import BRAKES

COMMAND = (
    "python -m runs.controller_airbrake.tune_c2 cs1 cs2a cs2b eu1 eu2 --airbrake <one_set|two_sets> "
    "--flights 50 --atmosphere flight --wind flight"
)


def main() -> None:
    grid = tuning.read_grid({brake: OUTPUT / f"tune_c2_{brake}.csv" for brake in BRAKES})
    best = tuning.best_rows(grid)
    common = tuning.common_rows(grid)
    document.write_csv_table("2_1_tuning", best)
    document.write_csv_table("2_1_common_gains", common)
    chosen = common[0]

    best_table = markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Air brake": row["airbrake"],
                "Factor below target": fixed(row["low_factor"], 0),
                "Flights": row["flights"],
                "Best k_p factor": fixed(row["k_p_factor"], 0),
                "Best k_d factor (s)": fixed(row["k_d_factor_s"]),
                "Cost J (m2)": fixed(row["j_m2"], 0),
                "J at the common gains (m2)": fixed(row["j_common_m2"], 0),
                "k_p factors within 10 % of the best": row["k_p_within_10_percent"],
                "E95 at the common gains (m)": fixed(row["e95_common_m"]),
            }
            for row in best
        ]
    )
    common_table = markdown_table(
        [
            {
                "k_p factor": fixed(row["k_p_factor"], 0),
                "k_d factor (s)": fixed(row["k_d_factor_s"]),
                "Mean of J / best J": fixed(row["mean_ratio"], 2),
                "Worst J / best J": fixed(row["worst_ratio"], 2),
            }
            for row in common[:8]
        ]
    )
    text = f"""
Cost J = mean of w error^2 + 100 m2 per full petal stroke, with w = 1 above the target and the "factor
below target" below it. Samples from 1000 on, which no other table uses, and only flights that the
petals can bring to the target. Setup M1-D2-E2-W2 with realistic sensors. The gains are relative to
the braking authority A0 of the nominal rocket: k_p = factor / A0.

**Best gains per rocket**

{best_table}

**One pair for all rockets**: for every pair, J divided by the best J of that rocket, air brake and factor

{common_table}

Chosen for all other tables: k_p factor {chosen["k_p_factor"]:.0f}, k_d factor {chosen["k_d_factor_s"]:.1f} s.
"""
    document.write_section("2.1", "Tuning of C2", text, COMMAND)
    print(text)


if __name__ == "__main__":
    main()
