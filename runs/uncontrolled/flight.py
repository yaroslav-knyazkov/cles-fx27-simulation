"""Uncontrolled flight of a case: the nominal flight and a Monte Carlo of the apogee.

Run from the project folder:
    python -m runs.uncontrolled.flight cs1 [--model planar] [--samples N]
Writes output/<case>/<model>/uncontrolled/.
"""

from utils.case.load_case import airframe_mass, load_case, read_toml
from utils.flight import monte_carlo
from utils.output.command import case_parser
from utils.output.results import print_values, run_folder, write_table
from utils.uncontrolled import plots, study


def main() -> None:
    options = case_parser(__doc__, samples=500).parse_args()
    case = read_toml("cases", options.case)
    scenario = load_case(options.case, options.model)

    nominal = study.nominal_metrics(scenario)
    flights = monte_carlo.run(
        scenario,
        airframe_mass(options.case),
        options.samples,
        max_step=case.get("monte_carlo_max_step", monte_carlo.MC_MAX_STEP),
    )
    apogees = monte_carlo.apogees(flights)
    summary = study.summary(case, nominal, flights, apogees)

    folder = run_folder(options.case, scenario["dynamics"], "uncontrolled")
    write_table(folder / "summary.csv", [summary])
    study.write_samples(folder, flights)
    title = f"{options.case}: {flights.samples} uncontrolled flights"
    plots.apogee_histogram(folder / "apogee.png", apogees, summary, title)
    print_values(summary, width=24)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
