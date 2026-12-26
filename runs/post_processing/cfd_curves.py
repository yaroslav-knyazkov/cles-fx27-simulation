"""c(M) from a few CFD points: which method, which Mach numbers, and the curves from a file.

Run from the project folder:
    python -m runs.post_processing.cfd_curves cs1 cs2a cs2b      methods and Mach numbers, synthetic
    python -m runs.post_processing.cfd_curves cs1 --points FILE  also the curves of that CFD file
Writes output/<case>/<model>/cfd_curves/. A file's curve is also written as mach,cx, which a
rocket config can fly with aero = "cfd". Method and limits: utils/post_processing/cfd_curves.py.

The Mach numbers are chosen for all the cases given together (mach_choice.csv, the same in every
case folder; its column `cases` says which), so give all three. The truths they are tried on are
INVENTED curves: the ranking compares choices, it does not predict the error of real CFD.
"""

import argparse
from pathlib import Path

from utils.post_processing import cfd_methods, cfd_study
from utils.post_processing import cfd_report as report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--points", type=Path, help="CSV of CFD points, see data/aerodynamics/")
    options = parser.parse_args()

    cases = [cfd_study.load_studied(case) for case in options.cases]
    sensitivities = {}
    for studied in cases:
        # How much the apogee reacts to c at each Mach number turns drag errors into metres.
        sensitivity = cfd_methods.apogee_sensitivity(studied.scenario)
        methods = cfd_study.compare_methods(studied, sensitivity)
        report.write_methods(studied, methods, sensitivity)
        report.print_methods(studied.case, methods, sensitivity)
        if options.points:
            report.curves_from_file(options.points, studied)
        sensitivities[studied.case] = sensitivity
        print(f"wrote {studied.folder}")

    report.write_choice(cfd_study.MachChoice(cases, sensitivities))


if __name__ == "__main__":
    main()
