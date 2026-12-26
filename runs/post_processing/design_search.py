"""Which shape flies highest: one variable at a time, then a bounded search over those that matter.

Run from the project folder:
    python -m runs.post_processing.design_search cs1 [--cg 1.0] [--cfd points.csv] [--no-mass-rate]
--cg   centre of mass at lift-off, m from the nose tip, of the present shape. There is no default:
       without it the fins are not searched and no static margin is checked.
--cfd  CFD points (see data/aerodynamics/); the drag build-up is corrected to them.
Bounds: config/design/bounds.toml (proposals). Writes output/<case>/<model>/design_search/; with
--cg, --cfd or other --bounds the folder name says so, and default results are not overwritten.
MASS IS HELD CONSTANT and fin flutter is not checked; the other limits:
utils/post_processing/design_search.py.
"""

import argparse
from pathlib import Path

from utils.output.results import run_folder
from utils.post_processing import design_report as report
from utils.post_processing import design_search
from utils.post_processing import design_study as steps


def study(case: str, options: argparse.Namespace) -> None:
    problem = steps.Problem(case, options.cg, options.cfd, options.bounds)
    name = design_search.run_name(options.cg, options.cfd, options.bounds)
    folder = run_folder(case, problem.scenario["dynamics"], name)

    # One variable at a time, then those that matter together.
    sweep = steps.one_at_a_time(problem)
    choice = steps.choose_variables(problem, sweep)
    found = steps.search_together(problem, choice)
    designs = {"present": problem.present}
    designs |= {steps.SEARCHES[label]: result.values for label, result in found.items()}

    # What the designs are worth: apogee, the mass that cancels the gain, drag of every part.
    mass_step, rate = options.mass_step, None
    if not options.no_mass_rate:
        present = problem.build(problem.present)
        rate = design_search.mass_exchange(present, mass_step, steps.FINE_STEP)
    summary = steps.summary_rows(problem, designs, mass_step, rate)
    impulses = steps.part_impulses(problem, designs)
    curves = steps.drag_curves(problem, designs)

    given = {
        "cg_given_m": "" if options.cg is None else options.cg,
        "cfd_file": "" if options.cfd is None else options.cfd.name,
    }
    tables = {
        "sweep": sweep,
        "summary": [row | given for row in summary],
        "best": [row | given for row in steps.variable_rows(problem, choice, found)],
        "components": report.impulse_rows(problem, impulses),
    }
    report.write_tables(folder, problem, tables, curves)
    lines = report.remarks(problem, choice, mass_step, rate)
    (folder / "remarks.txt").write_text("\n".join(lines) + "\n")
    report.plot_sweep(folder / "sweep.png", problem, sweep, choice.searched)
    gains, mach = [row["gain_m"] for row in summary[1:]], steps.highest_mach(problem)
    report.plot_components(folder / "components.png", problem, impulses, curves, mach, gains)
    report.print_report(problem, choice, found, summary, lines)
    print(f"  evaluations {[r.evaluations for r in found.values()]}; wrote {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--cg", type=float, help="centre of mass at lift-off, m from the nose tip")
    parser.add_argument("--cfd", type=Path, help="CSV of CFD points, see data/aerodynamics/")
    parser.add_argument("--bounds", type=Path, default=design_search.BOUNDS_FILE)
    parser.add_argument("--mass-step", type=float, default=0.1, help="kg, for the exchange rate")
    parser.add_argument("--no-mass-rate", action="store_true")
    options = parser.parse_args()
    if options.cg is not None and len(options.cases) > 1:
        parser.error("--cg belongs to one rocket: give one case")
    for case in options.cases:
        study(case, options)


if __name__ == "__main__":
    main()
