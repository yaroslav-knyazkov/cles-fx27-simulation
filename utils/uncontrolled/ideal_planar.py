"""Ideal mass and ideal drag in 2D (runs/uncontrolled/ideal_mass.py and runs/uncontrolled/ideal_drag.py with --model planar).

A 2D flight takes seconds, so this flies only the samples that can decide the answer: the highest
TOP_SHARE of the uncontrolled study. The value found is then checked with twice as many.

Needs, for the same case:
    python -m runs.uncontrolled.flight <case> --model planar       the apogee of every sample
    python -m runs.ideal_<mass|drag> <case> [--percentile]  the point-mass answer, the first guess
How much the answer moves with another seed is not repeated here: see the point-mass result.
"""

import csv
import math

import numpy as np

from utils.flight import monte_carlo
from utils.uncontrolled.idealize import Unreachable, with_value
from utils.case.load_case import airframe_mass
from utils.output.results import run_folder, write_table
from utils.paths import OUTPUT

TOP_SHARE = 0.08
CLOSE = 1.0  # m, the search stops this close to the limit
CHECK = 5.0  # m, allowed difference in the check with twice as many flights


def read_column(path, name: str) -> list[float]:
    if not path.is_file():
        raise SystemExit(f"{path} is missing: see utils/uncontrolled/ideal_planar.py for what to run first")
    with path.open(newline="") as file:
        return [float(row[name]) for row in csv.DictReader(file)]


def solve(
    scenario: dict,
    mass: float,
    kind: str,
    ceiling: float,
    known: np.ndarray,
    guess: float,
    percentile: float,
    workers: int = monte_carlo.PLANAR_WORKERS,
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


def report(
    case: str, kind: str, words: tuple, scenario: dict, ceiling: float, percentile: float
) -> None:
    """Solve, print and write output/<case>/planar/ideal_<kind>/."""
    suffix = "" if percentile == 100 else f"_p{percentile:g}"
    samples = OUTPUT / case / "planar" / "uncontrolled" / "samples.csv"
    known = np.array(read_column(samples, "apogee_agl_m"))
    answer = OUTPUT / case / "point" / f"ideal_{kind}" / f"result{suffix}.csv"
    guess = read_column(answer, "ideal")[0]
    solution = solve(scenario, airframe_mass(case), kind, ceiling, known, guess, percentile)

    current, ideal = solution["current"], solution["ideal"]
    name, unit, more, less = words
    if solution["at_current"] > ceiling:
        meaning = f"REQUIRED: the rocket must be at least this much {more}"
    else:
        meaning = f"NOT a requirement: it is below the limit, it could be this much {less}"
    row = {
        "case": case,
        "quantity": name,
        "current": current,
        "ideal": ideal,
        "change": ideal - current,
        "change_percent": 100 * (ideal / current - 1),
        "meaning": meaning,
        "ideal_point_mass": guess,
        "ceiling_m": ceiling,
        "percentile": percentile,
        "samples": known.size,
        "apogee_at_current_m": solution["at_current"],
        "apogee_at_ideal_m": solution["at_ideal"],
        "seed": scenario["seed"],
    }
    folder = run_folder(case, "planar", f"ideal_{kind}")
    write_table(folder / f"result{suffix}.csv", [row])
    print(f"{case}, 2D: {name} {current:.3f} -> {ideal:.3f} {unit}. {meaning}")
    print(f"wrote {folder}")
