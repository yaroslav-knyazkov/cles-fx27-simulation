"""Tasks 2.4 and 2.5 of the report: which part of the prediction plant matters, and C1, C2 and C3.

Run from the project folder (the gains of C2 are those in config/controllers/default.toml):
    python -m runs.report.controller [--samples 200] [--cases cs1 ...]
Writes output/report/2_4_sensitivity.csv, 2_5_comparison.csv and the sections 2.4 and 2.5 of
results.md. The flights are kept in output/report/raw/ and flown only once.
"""

import argparse

from utils.flight.parallel import FEW_WORKERS
from utils.report import controller, document
from utils.report import flights as fl

NAMES = {
    "Reference": "M1-D2-E2-W2",
    "Drag": "M1-D1-E2-W2",
    "Atmosphere": "M1-D2-E1-W2",
    "Wind": "M1-D2-E2-W1",
    "Simplest": "M1-D1-E1-W1",
    "Selected": "M1-D2-E1-W1",
    "ISA altimeter": "M1-D2-E1-W1, altimeter converts with the ISA",
}
SETUPS = fl.SETUPS | {
    "Simplest": fl.SIMPLEST,
    "Selected": fl.SELECTED,
    "ISA altimeter": fl.SELECTED | {"barometer_profile": "isa"},
}
COMPARED = ["Reference", "Simplest", "Selected"]
LABELS = {"case": "Rocket", "airbrake": "Air brake", "setup": "Setup"}
GROUPS = {"all": "All flights", "reachable": "Only the flights that the petals can bring to the target"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--cases", nargs="+", default=document.CASES)
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()

    rows = []
    for case in options.cases:
        for brake in fl.BRAKES:
            for name, setup in SETUPS.items():
                laws = fl.LAWS if name in COMPARED else ["C3"]
                arguments = fl.arguments(case, brake, setup)
                flown = fl.fly(arguments, laws, options.samples, options.workers)
                labels = {"case": case, "airbrake": brake, "setup": name, "plant": NAMES[name]}
                rows += controller.rows(flown, laws, **labels)
            print(f"{case} {brake}: flown", flush=True)

    command = f"python -m runs.report.controller --samples {options.samples}"
    write_sensitivity(rows, options.samples, command)
    write_comparison(rows, options.samples, command)


def _by_group(rows: list[dict], shown: dict, labels: dict) -> str:
    return "\n\n".join(
        f"**{title}**\n\n{controller.table(controller.pick(rows, flights=group), shown, labels)}"
        for group, title in GROUPS.items()
    )


def write_sensitivity(rows: list[dict], samples: int, command: str) -> None:
    rows = [row for row in rows if row["law"] == "C3" and row["setup"] not in ["Simplest"]]
    document.write_csv_table("2_4_sensitivity", rows)
    shown = {
        "n": ("Flights", 0),
        "mean_error_m": ("Mean error (m)", 1),
        "e95_m": ("E95 (m)", 1),
        "steps_per_call": ("Steps per call", 0),
    }
    text = f"""
Law C3, {samples} flights per rocket, realistic sensors, seed {document.SEED}. Reference M1-D2-E2-W2; every
other row changes one part. "Selected" (M1-D2-E1-W1) and "ISA altimeter" (the same, but the altimeter
converts pressure to height with the ISA instead of the pressure profile of the day) are extra rows.
E2 and W2 know the weather of each flight perfectly, so they show the best case.

{_by_group(rows, shown, LABELS)}
"""
    document.write_section("2.4", "Sensitivity to the prediction plant", text, command)


def write_comparison(rows: list[dict], samples: int, command: str) -> None:
    rows = [row for row in rows if row["setup"] in COMPARED]
    document.write_csv_table("2_5_comparison", rows)
    shown = {
        "n": ("Flights", 0),
        "mean_error_m": ("Mean error (m)", 1),
        "std_m": ("Std (m)", 1),
        "e95_m": ("E95 (m)", 1),
        "median_ms": ("Median time (ms)", 2),
        "worst_ms": ("Worst time (ms)", 1),
        "petal_movement_deg": ("Petal movement (deg)", 0),
    }
    text = f"""
{samples} flights per rocket, realistic sensors, seed {document.SEED}, C2 with the gains of task 2.1.
Reference M1-D2-E2-W2, simplest M1-D1-E1-W1, selected M1-D2-E1-W1. Times are of Python on this laptop
with other programs running, so the worst times include interruptions by Windows.

{_by_group(rows, shown, LABELS | {"law": "Law"})}
"""
    document.write_section("2.5", "Comparison of C1, C2 and C3", text, command)


if __name__ == "__main__":
    main()
