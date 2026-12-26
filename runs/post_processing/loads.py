"""Internal loads (axial N, shear V, bending M) along the rocket over a simulated flight.

Run from the project folder:
    python -m runs.post_processing.loads cs1 --structure example [--gust 10] [--design-angle 10]
Writes output/<case>/<model>/loads/.

The structure comes from config/structure/<name>.toml; the flight only gives the state (q, Mach,
thrust, propellant left, altitude, brake opening). The angle of attack is ASSUMED from the gust
(utils/post_processing/load_sweep.py). On the rail only the axial force is real (sideways rail
forces are not modelled: V = M = 0); a worst case found there is marked ON THE RAIL. The script's
hand-typed case takes the flight's own top speed and peak thrust together with a design angle; it
is a COMPARISON, not an upper bound (behind the thrust point the flight can exceed it).
"""

import argparse

from rocket_physics import api

from utils.case.load_case import load_case, read_toml
from utils.output.results import run_folder
from utils.post_processing import load_report as report
from utils.post_processing import load_study, load_sweep
from utils.post_processing.load_structure import load_structure

GUST = 10.0  # m/s, sideways, ASSUMED
DESIGN_ALPHA = 10.0  # deg, the script's default design angle


def read_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--structure", required=True, help="config/structure/<name>.toml")
    parser.add_argument("--gust", type=float, default=GUST, help="sideways gust, m/s (assumed)")
    parser.add_argument("--design-angle", type=float, default=DESIGN_ALPHA, help="deg")
    options = parser.parse_args()
    try:
        load_sweep.check_gust(options.gust)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= options.design_angle <= load_sweep.ALPHA_LIMIT_DEG:
        parser.error("--design-angle must be between 0 and 15 deg, the range of the model")
    return options


def main() -> None:
    options = read_options()
    structure = load_structure(options.structure)
    motor = read_toml("motors", read_toml("cases", options.case)["motor"])
    scenario = load_case(options.case)
    result = api.run_simulation("flight", scenario)
    history = api.flight_history(scenario, result)

    flight = load_sweep.flight_states(result, history, options.gust)
    study = load_study.solve(structure, result, history, flight, options.design_angle)

    folder = run_folder(options.case, scenario["dynamics"], "loads")
    report.write_tables(folder, structure, flight, study, options.gust, motor)
    title = report.figure_title(options.case, options.structure, flight)
    sets = {
        f"flight, gust {options.gust:g} m/s": study.flight,
        "parachute opening (errs high)": study.openings,
        f"{load_study.COMPARISON}, {options.design_angle:g} deg": study.typed,
    }
    report.plot_envelope(folder / "envelope.png", structure, sets, title)
    report.plot_joints(folder / "joints.png", structure, flight, study.flight, title)
    report.print_assumptions(structure, flight, options.gust, motor)
    report.print_openings(report.opening_rows(structure, study))
    report.print_worst_cases(structure, study)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
