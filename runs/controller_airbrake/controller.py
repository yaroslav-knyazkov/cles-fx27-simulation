"""Fly controller A (laws C1, C2, C3) on a case: the nominal flight and a Monte Carlo.

Run from the project folder:
    python -m runs.controller_airbrake.controller cs1 [--law C1|C2|C3|all] [--monte-carlo]
        [--samples N] [--controller NAME] [--airbrake NAME] [--model planar]
        [--drag split|linearised] [--atmosphere isa|flight] [--wind zero|flight]
The controller settings are config/controllers/<name>.toml (default: the case's `controller`, or
"default"). Writes output/<case>/<model>/controller/<name>_<airbrake>_<setup>/.
What is flown and what the controller knows: utils/controller_airbrake/closed_loop.py.
"""

import time

from utils.case.load_case import read_toml
from utils.controller_airbrake import error_table, plots
from utils.controller_airbrake.closed_loop import fly, make_setup, monte_carlo_flights
from utils.controller_airbrake.controllers import LAWS
from utils.flight.parallel import FEW_WORKERS
from utils.output.command import add_prediction_options, case_parser
from utils.output.results import run_folder, write_csv, write_table


def fly_nominal(setup: dict, laws: list[str], folder) -> None:
    rows = []
    for law in laws:
        flight = fly(setup, law, setup["scenario"], keep=True)
        error = f"error {flight['error_m']:+.1f} m"
        title = f"{setup['case']} {law} ({setup['name']}, {setup['plant']}): {error}"
        plots.controlled_flight(folder / f"flight_{law}.png", flight, setup["target"], title)
        rows.append(error_table.single_row(law, setup["target"], flight))
        print(
            f"{law}: apogee {flight['apogee_m']:.1f} m, {error}, petal movement "
            f"{flight['petal_movement']:.2f}, speed rms {flight['speed_rms_m_s']:.2f} m/s"
        )
    write_table(folder / "single.csv", rows)


def fly_monte_carlo(setup: dict, arguments: dict, laws: list[str], options, folder) -> None:
    start = time.perf_counter()
    flights = monte_carlo_flights(arguments, laws, range(options.samples), options.workers)
    print(f"{options.samples} samples in {time.perf_counter() - start:.0f} s")
    table = error_table.table14(setup, laws, flights)
    write_csv(folder / "monte_carlo.csv", error_table.flight_columns(flights, laws))
    write_table(folder / "table14.csv", table)
    title = f"{setup['case']}: {options.samples} flights, sensors '{setup['name']}'"
    plots.apogee_errors(folder / "errors.png", flights, laws, title)
    error_table.print_rows(table)


def main() -> None:
    parser = case_parser(__doc__, samples=200)
    parser.add_argument("--law", choices=[*LAWS, "all"], default="all")
    parser.add_argument("--monte-carlo", action="store_true")
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    parser.add_argument("--controller", help="name in config/controllers/")
    add_prediction_options(parser)
    options = parser.parse_args()

    name = options.controller or read_toml("cases", options.case).get("controller", "default")
    arguments = {"case_name": options.case, "controller_name": name}
    arguments |= {
        key: getattr(options, key) for key in ["model", "airbrake", "drag", "atmosphere", "wind"]
    }
    setup = make_setup(**arguments)
    laws = list(LAWS) if options.law == "all" else [options.law]
    run = f"controller/{name}_{setup['airbrake']}_{setup['plant']}"
    folder = run_folder(options.case, setup["scenario"]["dynamics"], run)

    print(f"target {setup['target']:.1f} m")
    fly_nominal(setup, laws, folder)
    if options.monte_carlo:
        fly_monte_carlo(setup, arguments, laws, options, folder)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
