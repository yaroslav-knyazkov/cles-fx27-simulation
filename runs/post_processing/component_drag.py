"""Drag of each part of a case's rocket: over one flight, over a Monte Carlo, and which part's
drag matters most for the apogee.

Run from the project folder:
    python -m runs.post_processing.component_drag cs1 [--samples N] [--workers N]
Writes output/<case>/<model>/component_drag/. The limits are those of
utils/post_processing/component_drag.py: drag up to apogee only, no interference between parts.
"""

import argparse

from utils.case.load_case import airframe_mass, load_case
from utils.flight import monte_carlo
from utils.flight.parallel import FEW_WORKERS
from utils.output.results import run_folder, write_csv, write_failures, write_table
from utils.post_processing import component_drag
from utils.post_processing import component_drag_report as report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()
    case, samples = options.case, options.samples
    if samples < 1:
        parser.error(f"--samples must be at least 1, got {samples}")
    scenario = load_case(case)
    folder = run_folder(case, scenario["dynamics"], "component_drag")

    # The nominal flight, at the case's own step.
    short, result = monte_carlo.to_apogee(scenario, scenario["integration"]["max_step"])
    drag = component_drag.flight_drag(short, result)
    write_csv(folder / "components.csv", report.flight_columns(drag))

    # Which part matters: the apogee with 10 % more and less drag on each.
    ranking = component_drag.ranking(scenario)
    write_table(folder / "ranking.csv", report.ranking_rows(ranking))

    study = component_drag.monte_carlo_drag(
        scenario, airframe_mass(case), samples, workers=options.workers
    )
    failed = study["failed"]
    write_failures(folder, failed)
    if failed:
        print(f"WARNING: {len(failed)} of {samples} samples FAILED: {failed[0][1]}")
    if len(failed) == samples:
        raise RuntimeError("every Monte Carlo sample failed")
    summary = report.summary_rows(drag, study)
    write_table(folder / "summary.csv", summary)

    title = f"{case}: drag by part, nominal flight"
    report.plot_over_time(folder / "drag_over_time.png", drag, title)
    title = f"{case}: drag coefficient by part"
    fastest = float(drag["mach"].max())
    report.plot_over_mach(folder / "cx_against_mach.png", scenario, fastest, title)
    apogee = result.metrics["apogee_agl"]
    title = f"{case}: which part's drag matters (apogee {apogee:.0f} m)"
    report.plot_ranking(folder / "ranking.png", ranking, title)
    title = f"{case}: {samples - len(failed)} flights, bar = median, whisker = 5 to 95 %"
    report.plot_monte_carlo(folder / "monte_carlo.png", study, title)
    report.print_report(ranking, summary, drag)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
