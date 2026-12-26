"""Ideal mass and ideal drag in 2D (runs/uncontrolled/ideal_*.py with --model planar).

A 2D flight takes seconds, so this flies only the samples that can decide the answer: the highest
TOP_SHARE of the uncontrolled study. The value found is then checked with twice as many.

Needs, for the same case:
    python -m runs.uncontrolled.flight <case> --model planar       the apogee of every sample
    python -m runs.uncontrolled.ideal_<mass|drag> <case> [--percentile]
                                                    the point-mass answer, the first guess
How much the answer moves with another seed is not repeated here: see the point-mass result.
"""

import math
from pathlib import Path

import numpy as np

from utils.case.load_case import airframe_mass
from utils.flight import monte_carlo
from utils.flight.parallel import FEW_WORKERS
from utils.output.results import read_table
from utils.paths import OUTPUT
from utils.uncontrolled import ideal_report
from utils.uncontrolled.idealize import Unreachable, with_value

TOP_SHARE = 0.08
CLOSE = 1.0  # m, the search stops this close to the limit
CHECK = 5.0  # m, allowed difference in the check with twice as many flights


def read_column(path: Path, name: str) -> list[float]:
    if not path.is_file():
        raise SystemExit(f"{path} is missing: utils/uncontrolled/ideal_planar.py says what to run")
    return [float(row[name]) for row in read_table(path)]


def solve(
    scenario: dict,
    mass: float,
    kind: str,
    ceiling: float,
    known: np.ndarray,
    guess: float,
    percentile: float,
    workers: int = FEW_WORKERS,
) -> dict:
    """The value of `kind` that puts the percentile of the apogees on the ceiling.

    known   apogee of every sample at the current value
    guess   where to look first
    """
    current = mass if kind == "mass" else 1.0
    order = np.argsort(known)[::-1]

    def limit(value: float, share: float) -> float:
        candidate, new_mass = with_value(scenario, mass, kind, value)
        chosen = order[: max(12, math.ceil(share * known.size))]
        flown = monte_carlo.apogees_of(candidate, new_mass, chosen, workers)
        every = np.full(known.size, flown.min())  # the others are lower; their value is not used
        every[chosen] = flown
        height = float(np.percentile(every, percentile))
        print(f"  {kind} {value:.4f}: p{percentile:g} at {height:.1f} m", flush=True)
        return height

    at_current = float(np.percentile(known, percentile))
    old, old_miss, value = current, at_current - ceiling, guess
    for _ in range(12):  # secant steps: the apogee is a smooth function of the value
        miss = limit(value, TOP_SHARE) - ceiling
        if abs(miss) < CLOSE:
            break
        if value == old or miss == old_miss:
            raise Unreachable("the apogee does not react to the value")
        step = -miss * (value - old) / (miss - old_miss)
        old, old_miss = value, miss
        value = min(max(value + step, 0.7 * value), 1.4 * value)
    else:
        raise Unreachable("the search did not settle")

    at_ideal = limit(value, 2 * TOP_SHARE)
    if abs(at_ideal - ceiling) > CHECK:
        raise RuntimeError(f"twice as many flights give {at_ideal:.1f} m: raise TOP_SHARE")
    return {"current": current, "ideal": value, "at_current": at_current, "at_ideal": at_ideal}


def answer(case: str, kind: str, scenario: dict, ceiling: float, percentile: float) -> dict:
    """The result row: the ideal value, what it means, and the apogee limit before and after."""
    samples = OUTPUT / case / "planar" / "uncontrolled" / "samples.csv"
    known = np.array(read_column(samples, "apogee_agl_m"))
    point = OUTPUT / case / "point" / f"ideal_{kind}" / ideal_report.file_name(percentile)
    guess = read_column(point, "ideal")[0]
    solution = solve(scenario, airframe_mass(case), kind, ceiling, known, guess, percentile)
    too_high = solution["at_current"] > ceiling
    return {
        **ideal_report.base_row(case, kind, solution["current"], solution["ideal"], too_high),
        "ideal_point_mass": guess,
        "ceiling_m": ceiling,
        "percentile": percentile,
        "samples": known.size,
        "apogee_at_current_m": solution["at_current"],
        "apogee_at_ideal_m": solution["at_ideal"],
        "seed": scenario["seed"],
    }
