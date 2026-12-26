"""Fin sizing: which span and chord are stable, how high each flies, a short list for CFD.

Run from the project folder:
    python -m runs.post_processing.fin_sizing cs1                  # the search (some minutes)
    python -m runs.post_processing.fin_sizing cs1 --cfd file.csv   # only the fin of a CFD file
Settings and limits: config/design/fins.toml. Masses: config/mass/<case>.toml (EXAMPLES).
Writes output/<case>/point/fin_sizing/. Formulas: utils/post_processing/fin_models.py and
fin_flight.py; the acceptance criterion: fin_settings.py.
"""

import argparse
from pathlib import Path

from utils.output.results import run_folder, with_conditions, write_table
from utils.post_processing import fin_plots as plots
from utils.post_processing import fin_report as report
from utils.post_processing import fin_search
from utils.post_processing.fin_cfd import read_cfd_fin


def study(case: str) -> None:
    """The best span and chord of every variant, and a short list of the best designs."""
    problem = fin_search.load_problem(case)
    rows = fin_search.search_grid(problem)
    designs = fin_search.finalist_designs(problem, rows)
    finalists = fin_search.fly_finalists(problem, designs)
    listed = fin_search.shortlist(problem, finalists)

    conditions = report.problem_conditions(problem)
    candidates = [{"candidate": name, **finalist.line} for name, finalist in listed.items()]
    lines = report.remarks(problem, rows, finalists, listed, conditions)

    folder = run_folder(case, "point", "fin_sizing")
    write_table(folder / "grid.csv", with_conditions(rows, conditions))
    write_table(folder / "candidates.csv", with_conditions(candidates, conditions))
    (folder / "remarks.txt").write_text("\n".join(lines) + "\n")
    plots.plot_map(folder / "map.png", problem, rows, listed, conditions)
    plots.plot_stability(folder / "stability.png", problem, listed, conditions)
    plots.plot_planar(folder / "planar.png", problem, listed, conditions)
    print(f"\n{case}")
    print("\n".join(f"  {line}" for line in lines[1:]))
    print(f"  wrote {folder}")


def study_cfd(case: str, path: Path) -> None:
    """The fin named in a CFD file: build-up values against CFD values."""
    problem = fin_search.load_problem(case)
    cfd = read_cfd_fin(path, problem.model.rocket)
    rows = fin_search.compare_with_cfd(problem, cfd)
    conditions = report.cfd_conditions(problem, cfd)
    lines = report.cfd_remarks(problem, rows, conditions)

    folder = run_folder(case, "point", "fin_sizing")
    write_table(folder / f"cfd_{path.stem}.csv", with_conditions(rows, conditions))
    (folder / f"cfd_{path.stem}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--cfd", type=Path, help="CFD data of one fin, see data/aerodynamics/")
    options = parser.parse_args()
    if options.cfd:
        study_cfd(options.case, options.cfd)
    else:
        study(options.case)


if __name__ == "__main__":
    main()
