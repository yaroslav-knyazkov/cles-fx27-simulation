"""Scale factor on c(M) that puts the highest Monte Carlo apogee on the case's max_apogee.

Run from the project folder: python -m runs.uncontrolled.ideal_drag cs1 [--samples N] [--percentile P]
                                                          [--model planar]  (utils/uncontrolled/ideal_planar.py)
Writes output/<case>/<model>/ideal_drag/.
"""

from utils.uncontrolled import ideal_report

if __name__ == "__main__":
    ideal_report.main("drag", __doc__)
