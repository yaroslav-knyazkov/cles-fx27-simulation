"""How good is each way of drawing c(M) from a few points, and which Mach numbers to run in CFD.

Tried on INVENTED truths: this ranks choices, it does not predict the error of real CFD.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from rocket_physics import api

from utils.case.aerodynamics import MACH
from utils.flight import monte_carlo
from utils.post_processing.cfd_curves import Curves, fly_with

METHODS = ("ratio", "additive", "linear", "quadratic", "theory")


# -- the methods ---------------------------------------------------------------------------------


def _shape(mach_points: list, cx_points: list) -> Callable:
    """A truth of its own shape: the theory function is not used."""
    return lambda f, m: np.interp(m, mach_points, cx_points)


# INVENTED curves, none is CFD or a measurement: a truth is called as truth(f, mach) with the
# theory function f(mach) -> c. The first six are changes of the theory; the last four have their
# own shapes (from the QA review), typical of published slender-rocket curves by eye only.
SYNTHETIC_TRUTHS: dict[str, Callable] = {
    "level_factor": lambda f, m: 1.15 * f(m),
    "level_offset": lambda f, m: f(m) + 0.07,
    "slope": lambda f, m: f(m) * (0.9 + 0.3 * m),
    "peak_earlier": lambda f, m: f(m + 0.05),
    "peak_later": lambda f, m: f(np.maximum(m - 0.05, 0.05)),
    "peak_higher": lambda f, m: f(m) + 0.12 * np.exp(-(((m - 1.05) / 0.12) ** 2)),
    "bucket_rise08": _shape(
        [0.0, 0.2, 0.6, 0.8, 0.9, 1.0, 1.1, 1.3, 3.0],
        [0.48, 0.45, 0.43, 0.44, 0.50, 0.63, 0.72, 0.65, 0.45],
    ),
    "falling_then_rise": _shape(
        [0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.05, 1.3, 3.0],
        [0.62, 0.55, 0.49, 0.455, 0.445, 0.47, 0.58, 0.70, 0.66, 0.45],
    ),
    "early_rise07": _shape(
        [0.0, 0.3, 0.55, 0.7, 0.8, 0.9, 1.05, 1.3, 3.0],
        [0.45, 0.42, 0.43, 0.47, 0.54, 0.64, 0.76, 0.68, 0.45],
    ),
    "gentle": _shape(
        [0.0, 0.3, 0.6, 0.8, 1.0, 1.2, 3.0], [0.40, 0.39, 0.39, 0.41, 0.52, 0.55, 0.40]
    ),
}


def reconstruct(
    method: str, points: np.ndarray, values: np.ndarray, theory: Callable, mach: np.ndarray
) -> np.ndarray:
    """The curve one method draws from `values` at the Mach numbers `points`."""
    if method == "ratio":
        return theory(mach) * np.interp(mach, points, values / theory(points))
    if method == "additive":
        return theory(mach) + np.interp(mach, points, values - theory(points))
    if method == "linear":
        return np.interp(mach, points, values)
    if method == "quadratic":
        return np.polyval(np.polyfit(points, values, len(points) - 1), mach)
    if method == "theory":
        return theory(mach)
    raise ValueError(f"unknown method {method!r}; known: {METHODS}")


def compare_methods(theory: Callable, points: np.ndarray, mach: np.ndarray) -> list[dict]:
    """Error of each method on each synthetic truth, inside and outside the points' range."""
    inside = (mach >= points[0]) & (mach <= points[-1])
    rows = []
    for truth_name, truth in SYNTHETIC_TRUTHS.items():
        exact = truth(theory, mach)
        values = truth(theory, points)
        for method in METHODS:
            error = 100 * np.abs(reconstruct(method, points, values, theory, mach) / exact - 1)
            rows.append(
                {
                    "truth": truth_name,
                    "method": method,
                    "rms_error_percent": float(np.sqrt(np.mean(error**2))),
                    "max_error_percent_inside": float(error[inside].max()),
                    "max_error_percent_outside": float(error[~inside].max(initial=0.0)),
                }
            )
    return rows


# -- which Mach numbers to run -------------------------------------------------------------------


@dataclass(frozen=True)
class Sensitivity:
    """Metres of apogee per unit of cx near each Mach node, for one rocket."""

    nodes: np.ndarray
    metres_per_cx: np.ndarray

    def apogee_change(self, error: Callable) -> float:
        """First-order apogee change (m) for a change error(mach) of the drag coefficient."""
        return float(np.sum(self.metres_per_cx * error(self.nodes)))

    def apogee_error_bound(self, error: Callable) -> float:
        """The same with errors of opposite sign not allowed to cancel."""
        return float(np.sum(np.abs(self.metres_per_cx * error(self.nodes))))


def apogee_sensitivity(scenario: dict, spacing: float = 0.05, delta: float = 0.02) -> Sensitivity:
    """One flight per Mach node, with a triangular bump of `delta` in cx at that node."""
    short, result = monte_carlo.to_apogee(scenario)
    top = float(api.flight_history(short, result).mach.max())
    # One node past the highest Mach flown: less drag or a changed rocket goes a little faster.
    nodes = np.arange(0.0, top + 2 * spacing, spacing)
    params = scenario["rocket"]["aero"]["params"]
    mach, cx = np.array(params["mach"]), np.array(params["cx"])
    values = []
    for index in range(len(nodes)):
        bump = np.interp(mach, nodes, np.eye(len(nodes))[index])
        changed = fly_with(short, Curves(mach, {}, cx + delta * bump, mach < 0))
        apogee = api.run_simulation("flight", changed).metrics["apogee_agl"]
        values.append((apogee - result.metrics["apogee_agl"]) / delta)
    return Sensitivity(nodes, np.array(values))


def rank_mach_sets(
    sensitivities: dict[str, Sensitivity],
    theories: dict[str, Callable],
    candidates: np.ndarray,
    count: int = 3,
) -> list[dict]:
    """Every choice of `count` Mach numbers for the ratio method, best first.

    The score is the largest apogee error (m, first order, with its sign: errors along the flight
    may cancel, as they would in the flight) over SYNTHETIC_TRUTHS and the cases. Rows: mach,
    worst_m, rms_m, case_worst_m, and worst_bound_m, the same with no cancelling allowed.
    """
    # Everything that does not depend on the choice: {case: (r at candidates, theory and truth
    # at the sensitivity's Mach nodes, one row per truth)}.
    prepared = {}
    for case, sensitivity in sensitivities.items():
        theory = theories[case]
        nodes = np.maximum(sensitivity.nodes, MACH[0])
        truths = SYNTHETIC_TRUTHS.values()
        prepared[case] = (
            np.array([truth(theory, candidates) / theory(candidates) for truth in truths]),
            nodes,
            theory(nodes),
            np.array([truth(theory, nodes) for truth in truths]),
            sensitivity.metres_per_cx,
        )

    rows = []
    for index in combinations(range(len(candidates)), count):
        points = candidates[list(index)]
        errors, bounds = [], []
        for ratios, nodes, theory_nodes, exact, metres in prepared.values():
            # Linear interpolation of the ratios as a matrix, the same for every truth.
            weights = np.array([np.interp(nodes, points, unit) for unit in np.eye(count)])
            error = theory_nodes * (ratios[:, index] @ weights) - exact
            errors.append(error @ metres)
            bounds.append(np.abs(error * metres).sum(axis=1))
        size = np.abs(errors)
        rows.append(
            {
                "mach": tuple(round(float(p), 3) for p in points),
                "worst_m": float(size.max()),
                "rms_m": float(np.sqrt(np.mean(size**2))),
                "case_worst_m": dict(zip(prepared, map(float, size.max(axis=1)), strict=True)),
                "worst_bound_m": float(np.max(bounds)),
            }
        )
    return sorted(rows, key=lambda row: (row["worst_m"], row["rms_m"]))
