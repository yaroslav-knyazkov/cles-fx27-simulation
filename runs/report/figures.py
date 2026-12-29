"""The figures of the report, as PDF and PNG in output/report/.

Run from the project folder, after runs.report.controller and runs.uncontrolled.flight of all rockets:
    python -m runs.report.figures [--airbrake one_set]
"""

import argparse

import numpy as np

from utils.case.load_case import load_case, read_toml
from utils.case.target import target_apogee
from utils.controller_airbrake import sizing_study
from utils.controller_airbrake.closed_loop import fly, make_setup
from utils.controller_airbrake.sizing import area_curve
from utils.flight.parallel import FEW_WORKERS
from utils.output.results import read_table
from utils.paths import OUTPUT
from utils.report import figures
from utils.report import flights as fl
from utils.report.document import CASES, rocket_name

C_B = 1.2
FLIGHTS = 200


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()

    for brake in fl.BRAKES:
        setup = make_setup(**fl.arguments("cs1", brake, fl.REFERENCE))
        flown = {law: fly(setup, law, setup["scenario"], keep=True) for law in fl.LAWS}
        figures.controlled_flight(f"figure_controlled_cs1_{brake}", flown, setup["target"])
        errors = {}
        for case in CASES:
            arguments = fl.arguments(case, brake, fl.REFERENCE)
            found = fl.fly(arguments, fl.LAWS, FLIGHTS, options.workers)
            chosen = fl.groups(found)["reachable"]
            errors[rocket_name(case)] = {law: found[f"{law}_error_m"][chosen] for law in fl.LAWS}
        figures.apogee_errors(f"figure_apogee_errors_{brake}", errors)

    curves, uncontrolled = {}, {}
    for case in CASES:
        config, target = read_toml("cases", case), target_apogee(case, "point")
        start = sizing_study.nominal_start(load_case(case, "point"), config["airbrake_rules"])
        curves[rocket_name(case)] = area_curve(start.drags(C_B), start.states, start.first, target)
        rows = read_table(OUTPUT / case / "point" / "uncontrolled" / "samples.csv")
        uncontrolled[rocket_name(case)] = {
            "apogees": np.array([float(row["apogee_agl_m"]) for row in rows]),
            "target": target,
            "limit": config.get("max_apogee"),
        }
    areas = {
        text: read_toml("airbrakes", brake)["area_m2"] * 1e4
        for brake, text in zip(fl.BRAKES, ["one set", "two sets"], strict=True)
    }
    figures.area_over_time("figure_required_area", curves, areas)
    figures.uncontrolled_apogees("figure_uncontrolled_apogees", uncontrolled)


if __name__ == "__main__":
    main()
