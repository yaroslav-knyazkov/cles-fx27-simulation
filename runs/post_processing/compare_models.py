"""Point mass against 2D, for every result that exists in both.

Run from the project folder: python -m runs.post_processing.compare_models
Writes output/comparison/: one table per simulation and a plot per rocket. It flies nothing.
"""

from runs.everything import CASES
from utils.output.results import print_table, write_table
from utils.paths import OUTPUT
from utils.post_processing import model_comparison as comparison

FOLDER = OUTPUT / "comparison"


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    tables = {"uncontrolled": [], "brake_area": [], "controller": [], "ideal": []}
    for case in CASES:
        flights = comparison.same_flights(case)
        if flights is not None:
            tables["uncontrolled"].append(comparison.apogee_row(case, *flights))
            comparison.plot_apogees(FOLDER / f"apogee_{case}.png", case, *flights)
        tables["brake_area"] += comparison.brake_area_rows(case)
        tables["controller"] += comparison.controller_rows(case)
        tables["ideal"] += comparison.ideal_rows(case)

    for name, rows in tables.items():
        print(f"\n{name}")
        if rows:
            write_table(FOLDER / f"{name}.csv", rows)
            print_table(rows)
        else:
            print("  nothing exists in both models yet")
    print(f"\nwrote {FOLDER}")


if __name__ == "__main__":
    main()
