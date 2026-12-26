"""Required air brake size (Algorithm 2 of the report) on the nominal flight and a Monte Carlo.

Run from the project folder:
    python -m runs.controller_airbrake.brake_area cs1 [--model planar] [--samples N] [--area CM2]
Needs output/<case>/<model>/uncontrolled/ (run runs.uncontrolled.flight first).
Writes output/<case>/<model>/brake_area/.

With --model planar the powered flight is 2D. The coast after it is always the point mass of
utils/flight/coast.py, which starts from the 2D state (as in the report's Algorithm 2).
The equations are in utils/controller_airbrake/sizing.py.
"""

from utils.case.load_case import airframe_mass, get, load_case, read_toml
from utils.case.target import target_apogee
from utils.controller_airbrake import plots, sizing, sizing_study
from utils.flight import monte_carlo
from utils.flight.coast import Coast, flight_states
from utils.flight.opening import nominal_opening, state_at
from utils.output.command import case_parser
from utils.output.results import print_values, run_folder, write_csv, write_table

DEFAULT_BRAKE = "v1"  # if the case names no air brake


def main() -> None:
    parser = case_parser(__doc__, samples=200)
    parser.add_argument("--area", type=float, help="brake area (cm^2) to check, default: v1's")
    options = parser.parse_args()
    case = read_toml("cases", options.case)
    rules = get(case, "airbrake_rules", f"config/cases/{options.case}.toml")
    brake_name = case.get("airbrake", DEFAULT_BRAKE)
    brake = read_toml("airbrakes", brake_name)
    c_b = brake["drag_coefficient"]
    area = brake["area_m2"] * 1e4 if options.area is None else options.area
    scenario = load_case(options.case, options.model)
    target = target_apogee(options.case, scenario["dynamics"])

    # The nominal flight: the size needed at the earliest opening moment, and at later ones.
    short, flight = monte_carlo.to_apogee(scenario, max_step=0.01)
    states = flight_states(flight, short)
    first = nominal_opening(states, scenario["motor"]["burn_time"], rules)
    start = state_at(states, first)
    coast = Coast(scenario)
    mach_0 = coast.mach(*start)
    drags = [sizing.DragModel(name, coast, mach_0, c_b) for name in sizing.MODELS]
    curve = sizing.area_curve(drags, states, first, target)
    table = sizing.model_table(drags, start, curve, target, area)
    nominal = {
        "target_apogee_m": target,
        "free_apogee_m": flight.metrics["apogee_agl"],
        "opening_time_s": float(states["t"][first]),
        "opening_height_m": start[0],
        "mach_0": mach_0,
        "c_b": c_b,
        "brake": brake_name,
    }

    # The size each Monte Carlo flight needs.
    flights = sizing_study.fly_samples(
        scenario, airframe_mass(options.case), rules, target, options.samples, area, c_b
    )
    summary = sizing_study.summary(flights, target, area)

    folder = run_folder(options.case, scenario["dynamics"], "brake_area")
    write_table(folder / "table.csv", table)
    write_csv(folder / "curve.csv", curve)
    write_table(folder / "nominal.csv", [nominal])
    write_csv(folder / "monte_carlo.csv", flights)
    write_table(folder / "summary.csv", [summary])
    title = f"{options.case}: brake area needed to reach {target:.0f} m (nominal flight)"
    plots.area_over_time(folder / "area_over_time.png", curve, area, title)
    title = f"{options.case}: area needed by {options.samples} flights, open at the earliest"
    plots.area_histogram(folder / "area_histogram.png", flights["area_needed_cm2"], summary, title)
    print_values(nominal | summary)
    sizing.print_table(table, area)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
