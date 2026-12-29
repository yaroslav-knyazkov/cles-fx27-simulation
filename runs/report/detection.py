"""Tasks 5.1 and 5.2 of the report: detection of lift-off and burnout, and the valid state.

Run from the project folder:
    python -m runs.report.detection [--samples 200] [--cases cs1 ...]
Writes output/report/5_1_detection.csv, 5_1_cost.csv, 5_2_valid_state.csv and the sections 5.1 and 5.2 of
results.md. The rules: utils/controller_airbrake/detection.py, config/controllers/default.toml.
"""

import argparse

from utils.flight.parallel import FEW_WORKERS
from utils.report import detection, document
from utils.report import flights as fl
from utils.report.document import fixed, markdown_table, rocket_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--cases", nargs="+", default=document.CASES)
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()

    times, costs, states = [], [], []
    for case in options.cases:
        for brake in fl.BRAKES:
            found = detection.study(case, brake, options.samples, options.workers)
            if brake == fl.BRAKES[0]:  # flown with closed petals: the same for both brakes
                times += found["times"]
            costs += found["costs"]
            states.append(found["state"])
            print(f"{case} {brake}: flown", flush=True)
    document.write_csv_table("5_1_detection", times)
    document.write_csv_table("5_1_cost", costs)
    document.write_csv_table("5_2_valid_state", states)

    command = f"python -m runs.report.detection --samples {options.samples}"
    write_detection(times, costs, options.samples, command)
    write_state(states, options.samples, command)


def write_detection(times: list[dict], costs: list[dict], samples: int, command: str) -> None:
    time_table = markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Burn time": f"{row['burn_factor']:.0%}",
                "Event": row["event"],
                "Mean error (s)": fixed(row["mean_error_s"], 2),
                "Earliest (s)": fixed(row["earliest_s"], 2),
                "Latest (s)": fixed(row["latest_s"], 2),
                "Too early": row["too_early"],
                "Never": row["never"],
            }
            for row in times
        ]
    )
    cost_table = markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Air brake": row["airbrake"],
                "Burn time": f"{row['burn_factor']:.0%}",
                **{
                    f"E95, {name} (m)": fixed(row[f"e95_{key}_m"])
                    for key, name in detection.STARTS.items()
                },
                **{
                    f"Mean, {name} (m)": fixed(row[f"mean_{key}_m"])
                    for key, name in detection.STARTS.items()
                },
            }
            for row in costs
        ]
    )
    text = f"""
{samples} flights per rocket with sensor noise, law C3, setup M1-D2-E1-W1. "Acceleration" is the
reading of the accelerometer minus g sin(rail elevation), which it shows at rest on the rail, because an
accelerometer does not measure gravity. "without correction" uses the reading as it is. The burn
time is the nominal one times the factor, with the same impulse; the timer always uses 1.1 times
the nominal burn time, counted from the detected lift-off.

**Time error against the true event** (positive: too late)

{time_table}

**Cost: apogee errors when the controller starts at the detected burnout** (all flights)

{cost_table}
"""
    document.write_section("5.1", "Detection of lift-off and burnout", text, command)


def write_state(states: list[dict], samples: int, command: str) -> None:
    table = markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Air brake": row["airbrake"],
                "Height std (m)": fixed(row["height_std_m"], 2),
                "Height error, 95 % / largest (m)": f"{fixed(row['height_error_p95_m'])} / "
                f"{fixed(row['height_error_max_m'])}",
                "Speed std (m/s)": fixed(row["speed_std_m_s"], 2),
                "Speed error, 95 % / largest (m/s)": f"{fixed(row['speed_error_p95_m_s'])} / "
                f"{fixed(row['speed_error_max_m_s'])}",
                "Flights with an invalid state": row["flights_with_invalid_state"],
            }
            for row in states
        ]
    )
    text = f"""
{samples} controlled flights per rocket, C3, M1-D2-E1-W1, from burnout to the apogee. "std" is the
largest standard deviation that the filter reports in any flight; the errors are the true ones, the
largest of each flight, as the 95 % value over the flights and the largest of all. Limits of the
report: 10 m and 2 m/s.

{table}
"""
    document.write_section("5.2", "Valid state", text, command)


if __name__ == "__main__":
    main()
