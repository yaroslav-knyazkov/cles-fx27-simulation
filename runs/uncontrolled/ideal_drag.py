"""Scale factor on c(M) that puts the highest Monte Carlo apogee on the case's max_apogee.

Run from the project folder:
    python -m runs.uncontrolled.ideal_drag cs1 [--samples N] [--percentile P] [--model planar]
In 2D it first needs runs.uncontrolled.flight in 2D and the point-mass answer of this run.
Writes output/<case>/<model>/ideal_drag/.
"""

from utils.case.load_case import load_case
from utils.uncontrolled import ideal_planar, ideal_report, idealize

KIND = "drag"


def main() -> None:
    options, ceiling = ideal_report.read_options(__doc__)
    case, percentile = options.case, options.percentile
    scenario = load_case(case, options.model)
    if scenario["dynamics"] == "planar":
        row = ideal_planar.answer(case, KIND, scenario, ceiling, percentile)
    else:
        row = idealize.answer(case, KIND, scenario, ceiling, percentile, options.samples)
    ideal_report.save(row, KIND, scenario["dynamics"])


if __name__ == "__main__":
    main()
