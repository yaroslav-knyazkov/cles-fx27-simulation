"""Which airframe mass, or which drag scale, puts the HIGHEST Monte Carlo apogee on the ceiling?

With `percentile` 99 instead of 100, 1 % of the flights may exceed the ceiling; that answer
depends much less on the sample set than the single highest flight.

Only the one parameter changes; everything else keeps its case value. Every candidate uses the
same seed, so the same random draws, and the highest apogee changes smoothly with the parameter:
a bracketing root finder can solve it.
"""

import copy

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from utils.case import load_case
from utils.flight import monte_carlo
from utils.flight.parallel import WORKERS
from utils.uncontrolled import ideal_report

# kind -> (smallest step of the answer, what it is)
TOLERANCE = {"mass": 0.005, "drag": 0.001}  # kg, factor


class Unreachable(Exception):
    """No value of the parameter puts the highest apogee on the ceiling."""


def with_value(scenario: dict, airframe_mass: float, kind: str, value: float) -> tuple[dict, float]:
    """(scenario, airframe mass) with the airframe mass (kg) or the c(M) scale factor changed."""
    result = copy.deepcopy(scenario)
    if kind == "mass":
        # The extra mass is spread like the present one: same CG, inertia in proportion (2D only).
        before = result["rocket"]["dry_mass"]
        result["rocket"]["dry_mass"] += value - airframe_mass
        factor = result["rocket"]["dry_mass"] / before
        inertia = result["rocket"]["inertia_dry"]
        result["rocket"]["inertia_dry"] = {axis: factor * i for axis, i in inertia.items()}
        return result, value
    aero = result["rocket"]["aero"]["params"]
    aero["cx"] = [value * cx for cx in aero["cx"]]
    return result, airframe_mass


def best_mass(scenario: dict, airframe_mass: float, max_step: float) -> float:
    """The airframe mass with the highest nominal apogee. Lighter than this, a rocket coasts
    worse and the apogee falls again, so the answer is searched on the heavy side of it."""

    def minus_apogee(mass: float) -> float:
        candidate, _ = with_value(scenario, airframe_mass, "mass", mass)
        return -monte_carlo.to_apogee(candidate, max_step)[1].metrics["apogee_agl"]

    return minimize_scalar(
        minus_apogee, bounds=(0.2, 3 * airframe_mass), method="bounded", options={"xatol": 0.05}
    ).x


def find_root(excess, current: float, lowest: float, tolerance: float) -> float:
    """The value above `lowest` where `excess` (highest apogee - ceiling, falling with the value)
    is zero. `current` is where the search starts."""
    low = high = max(current, lowest)
    if excess(low) > 0:  # too high: go heavier / draggier until it is below
        for _ in range(15):
            low, high = high, 1.25 * high
            if excess(high) < 0:
                break
        else:
            raise Unreachable(f"still above the ceiling at {high:.3f}")
    else:  # below the ceiling: go lighter / less draggy until it is above
        while excess(low) < 0:
            if low <= lowest:
                raise Unreachable(
                    f"even at {low:.3f} the highest apogee is {-excess(low):.0f} m below it"
                )
            low, high = max(lowest, 0.8 * low), low
    return brentq(excess, low, high, xtol=tolerance)


def solve(
    scenario: dict,
    airframe_mass: float,
    kind: str,
    ceiling: float,
    samples: int,
    workers: int = WORKERS,
    max_step: float = monte_carlo.MC_MAX_STEP,
    percentile: float = 100.0,
) -> dict:
    """kind "mass" (airframe mass, kg) or "drag" (factor on c(M)).

    Returns current and ideal value, the apogees of the Monte Carlo at both, and `evaluate`
    (value, seed -> apogees) to probe further.
    """
    current = airframe_mass if kind == "mass" else 1.0
    seen = {}

    def evaluate(value: float, seed: int = scenario["seed"]) -> np.ndarray:
        if (value, seed) not in seen:
            candidate, mass = with_value(scenario, airframe_mass, kind, value)
            candidate["seed"] = seed
            result = monte_carlo.run(candidate, mass, samples, workers, max_step)
            seen[value, seed] = monte_carlo.apogees(result)
            print(
                f"  {kind} {value:.4f}: highest apogee {seen[value, seed].max():.1f} m, "
                f"p{percentile:g} {np.percentile(seen[value, seed], percentile):.1f} m"
            )
        return seen[value, seed]

    def excess(value: float) -> float:
        return float(np.percentile(evaluate(value), percentile) - ceiling)

    lowest = best_mass(scenario, airframe_mass, max_step) if kind == "mass" else 0.1
    ideal = find_root(excess, current, lowest, TOLERANCE[kind])
    return {
        "current": current,
        "ideal": ideal,
        "before": evaluate(current),
        "after": evaluate(ideal),
        "evaluate": evaluate,
        "percentile": percentile,
    }


def seed_shift(solution: dict, ceiling: float, seed: int) -> float:
    """How far the ideal value moves with another sample set (linearised at the ideal value:
    one Monte Carlo with the new seed, divided by the slope)."""
    evaluate, ideal = solution["evaluate"], solution["ideal"]

    def limit(apogees: np.ndarray) -> float:
        return np.percentile(apogees, solution["percentile"])

    other = solution["current"]  # already flown: gives the slope for free
    if abs(other - ideal) < 0.02 * ideal:
        other = 1.02 * ideal
    slope = (limit(evaluate(other)) - limit(evaluate(ideal))) / (other - ideal)
    return float(-(limit(evaluate(ideal, seed)) - ceiling) / slope)


def answer(
    case: str, kind: str, scenario: dict, ceiling: float, percentile: float, samples: int
) -> dict:
    """The result row: the ideal value, what it means, and the apogees before and after."""
    mass = load_case.airframe_mass(case)
    try:
        solution = solve(scenario, mass, kind, ceiling, samples, percentile=percentile)
    except Unreachable as problem:
        name = ideal_report.WORDS[kind][0]
        raise SystemExit(
            f"{case}: the {ceiling:.0f} m limit cannot be reached by {name}: {problem}"
        ) from None
    before, after = solution["before"], solution["after"]
    too_high = bool(np.percentile(before, percentile) > ceiling)
    return {
        **ideal_report.base_row(case, kind, solution["current"], solution["ideal"], too_high),
        "shift_with_other_seed": seed_shift(solution, ceiling, scenario["seed"] + 1),
        "ceiling_m": ceiling,
        "percentile": percentile,
        "samples": samples,
        "seed": scenario["seed"],
        **{f"before_{k}_m": v for k, v in monte_carlo.apogee_statistics(before).items()},
        **{f"after_{k}_m": v for k, v in monte_carlo.apogee_statistics(after).items()},
    }
