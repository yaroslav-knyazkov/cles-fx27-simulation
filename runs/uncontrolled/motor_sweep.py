"""Every EuRoC motor in the airframe of its type (config/airframe.toml), ISA.

Run from the project folder:
    python -m runs.uncontrolled.motor_sweep [--model planar] [--monte-carlo] [--samples N]
                                            [--motors NAME ...]
Writes output/motor_sweep/<model>/. It ranks the motors; choosing one is up to you.
"""

import argparse

from utils.case.load_case import MODELS
from utils.output.results import print_table, write_table
from utils.paths import OUTPUT
from utils.uncontrolled import plots, sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monte-carlo", action="store_true")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--model", choices=MODELS, default="point")
    parser.add_argument("--motors", nargs="+", help="only these (names in config/motors/)")
    options = parser.parse_args()

    rows = []
    for name in options.motors or sweep.euroc_motors():
        scenario, motor, mass = sweep.sweep_scenario(name, options.model)
        row = sweep.nominal_row(scenario, motor)
        if options.monte_carlo:
            row |= sweep.monte_carlo_row(scenario, mass, options.samples)
        rows.append(row)
        print(f"{len(rows):2d} {name}: {row['apogee_m']} m", flush=True)
    rows.sort(key=lambda row: row["apogee_m"], reverse=True)

    folder = OUTPUT / "motor_sweep" / options.model
    folder.mkdir(parents=True, exist_ok=True)
    name = "sweep_monte_carlo" if options.monte_carlo else "sweep"
    write_table(folder / f"{name}.csv", rows)
    plots.motor_ranking(folder / f"{name}.png", rows, sweep.TARGETS, options.model)
    print_table(rows)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
