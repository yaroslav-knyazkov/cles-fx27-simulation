"""Tasks 5.3 and 5.4 of the report: what faults and turbulence do to the apogee.

Run from the project folder:
    python -m runs.report.faults [--samples 200]
Writes output/report/5_3_faults.csv, 5_4_gusts.csv and the sections 5.3 and 5.4 of results.md.
"""

import argparse

from utils.flight.parallel import FEW_WORKERS
from utils.report import document, faults
from utils.report import flights as fl
from utils.report.document import fixed, markdown_table, rocket_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()
    command = f"python -m runs.report.faults --samples {options.samples}"

    rows = []
    for case in faults.CASES:
        for brake in fl.BRAKES:
            rows += faults.study(case, brake, faults.FAULTS, options.samples, options.workers)
            print(f"faults {case} {brake}: flown", flush=True)
    document.write_csv_table("5_3_faults", rows)
    text = f"""
{options.samples} flights, law C3, setup M1-D2-E1-W1, all flights and then only those that the petals can bring
to the target. A lost sensor gives no readings from burnout, or from 5 s after it, on. "goes on": the
controller uses the estimate from the other sensor (`sensors_needed = 1`). "opens fully" and
"closes": it goes to that opening and stays there. Blocked petals are stuck at that opening from burnout on,
whatever the limit of the opening.

{_table(rows, "Fault")}
"""
    document.write_section("5.3", "Faults", text, command)

    rows = []
    for case in document.CASES:
        for brake in fl.BRAKES:
            rows += faults.study(case, brake, faults.gusts(), options.samples, options.workers)
            print(f"gusts {case} {brake}: flown", flush=True)
    document.write_csv_table("5_4_gusts", rows)
    text = f"""
{options.samples} flights, law C3, setup M1-D2-E1-W1. Turbulence with the Dryden spectrum (MIL-F-8785C, 1980,
section 3.7), added to the horizontal wind of plant A as a frozen field over the height, scale
533 m, standard deviation of each horizontal component as given. Vertical gusts are not included.

{_table(rows, "Turbulence")}
"""
    document.write_section("5.4", "Gusts", text, command)


def _table(rows: list[dict], name: str) -> str:
    return markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Air brake": row["airbrake"],
                name: row["variant"],
                "Mean error (m)": fixed(row["mean_error_m"]),
                "E95 (m)": fixed(row["e95_m"]),
                "Mean error, reachable (m)": fixed(row["reachable_mean_error_m"]),
                "E95, reachable (m)": fixed(row["reachable_e95_m"]),
            }
            for row in rows
        ]
    )


if __name__ == "__main__":
    main()
