"""Which method and which Mach numbers give the best c(M) from a few CFD points?

The truths the choices are tried on are INVENTED curves (cfd_methods.SYNTHETIC_TRUTHS): the ranking
compares choices, it does not predict the error of real CFD. Used by
runs/post_processing/cfd_curves.py.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.aerodynamics import openrocket_cx
from utils.case.load_case import load_case, read_toml
from utils.flight import monte_carlo
from utils.output.results import run_folder
from utils.post_processing import cfd_curves, cfd_methods
from utils.post_processing.conditions import conditions

USUAL = (0.3, 0.6, 0.9)
# Recommended before the truths with their own shapes were added; kept for comparison.
EARLIER = (0.3, 0.75, 0.85)
COUNTS = (3, 4, 5)
# Sets flown per count: the best by the first-order estimate, and by the estimate with no
# cancelling of errors along the flight. The final order is that of the flights.
FLOWN_BY_ESTIMATE, FLOWN_BY_BOUND = 20, 10
FLIGHT_STEP = 0.05  # s, of these flights; apogee within 0.6 m of the case's 0.01 s
# Below Mach 0.2 a compressible CFD solver converges badly (rule of thumb, not checked).
CANDIDATES = np.round(np.arange(0.2, 1.2001, 0.05), 3)
PLOT_MACH = np.linspace(0.05, 1.3, 251)


@dataclass(frozen=True)
class Studied:
    """One case of the study."""

    case: str
    folder: Path
    scenario: dict
    theory: Callable  # c(M) of the drag build-up
    ceiling: float | None  # m above ground

    def conditions(self) -> str:
        """What the study of the synthetic truths rests on."""
        base = monte_carlo.to_apogee(self.scenario)[1].metrics["apogee_agl"]
        return conditions(
            ceiling=self.ceiling,
            base=base,
            extra=("the truths are invented (synthetic) not CFD",),
        )


def load_studied(case: str) -> Studied:
    scenario = load_case(case)
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    return Studied(
        case,
        run_folder(case, scenario["dynamics"], "cfd_curves"),
        scenario,
        lambda mach: openrocket_cx(geometry, np.asarray(mach, dtype=float)),
        read_toml("cases", case).get("max_apogee"),
    )


def compare_methods(studied: Studied, sensitivity: cfd_methods.Sensitivity) -> list[dict]:
    """The error of every method on every truth, from points at the USUAL Mach numbers."""
    theory, points = studied.theory, np.array(USUAL)
    rows = cfd_methods.compare_methods(theory, points, PLOT_MACH[PLOT_MACH <= 1.2 + 1e-9])
    for row in rows:
        truth, method = cfd_methods.SYNTHETIC_TRUTHS[row["truth"]], row["method"]
        values = truth(theory, points)

        def difference(mach, truth=truth, method=method, values=values):
            mach = np.maximum(mach, PLOT_MACH[0])
            curve = cfd_methods.reconstruct(method, points, values, theory, mach)
            return curve - truth(theory, mach)

        row["apogee_error_m"] = sensitivity.apogee_change(difference)
    return rows


def flown_errors(studied: Studied, points: np.ndarray, exact: dict) -> dict:
    """{truth: apogee error (m)} of the ratio method, by flying the truth and the curve.

    `exact` keeps the apogee of each truth, so that it is flown once per case.
    """
    theory = studied.theory
    short, _ = monte_carlo.to_apogee(studied.scenario, FLIGHT_STEP)
    mach = np.array(short["rocket"]["aero"]["params"]["mach"])

    def apogee(cx):
        flown = cfd_curves.fly_with(short, cfd_curves.Curves(mach, {}, cx, mach < 0))
        return api.run_simulation("flight", flown).metrics["apogee_agl"]

    errors = {}
    for name, truth in cfd_methods.SYNTHETIC_TRUTHS.items():
        if name not in exact:
            exact[name] = apogee(truth(theory, mach))
        curve = cfd_methods.reconstruct("ratio", points, truth(theory, points), theory, mach)
        errors[name] = apogee(curve) - exact[name]
    return errors


def shortlist(rows: list[dict]) -> list[tuple]:
    """The sets of Mach numbers worth flying, from the ranking by estimate."""
    by_bound = sorted(rows, key=lambda row: row["worst_bound_m"])
    sets = [row["mach"] for row in rows[:FLOWN_BY_ESTIMATE] + by_bound[:FLOWN_BY_BOUND]]
    every = {row["mach"] for row in rows}
    return list(dict.fromkeys(sets + [choice for choice in (USUAL, EARLIER) if choice in every]))


class MachChoice:
    """The same Mach numbers for all cases: shortlisted by the estimate, chosen by flying."""

    def __init__(self, studied: list[Studied], sensitivities: dict):
        self.studied = studied
        self.cases = "+".join(s.case for s in studied)
        theories = {s.case: s.theory for s in studied}
        self.ranked = {
            count: cfd_methods.rank_mach_sets(sensitivities, theories, CANDIDATES, count)
            for count in COUNTS
        }
        self.sets = {count: shortlist(rows) for count, rows in self.ranked.items()}
        self.flown: dict = {}  # {set: {case: {truth: apogee error}}}
        for one in studied:
            exact: dict = {}
            for count, sets in self.sets.items():
                print(f"{one.case}: flying {len(sets)} sets of {count} Mach numbers", flush=True)
                for choice in sets:
                    errors = flown_errors(one, np.array(choice), exact)
                    self.flown.setdefault(choice, {})[one.case] = errors

    def errors(self, choice: tuple) -> list[tuple[str, str, float]]:
        """(case, truth, apogee error in m) of every flight with this set."""
        return [
            (case, truth, error)
            for case, errors in self.flown[choice].items()
            for truth, error in errors.items()
        ]

    def worst(self, choice: tuple, case: str | None = None) -> float:
        """The largest error of a set, over all cases or in one."""
        return max(abs(error) for name, _, error in self.errors(choice) if case in (None, name))

    def order(self, count: int) -> list[tuple]:
        """The sets with this many points, best first."""
        return sorted(self.sets[count], key=self.worst)

    def table(self) -> list[dict]:
        """mach_choice.csv: one row per set flown."""
        rows = []
        for count, ranked in self.ranked.items():
            position = {row["mach"]: i for i, row in enumerate(ranked)}
            order = self.order(count)
            for rank, choice in enumerate(order, start=1):
                estimate = ranked[position[choice]]
                rows.append(
                    {
                        "cases": self.cases,
                        "points": count,
                        "rank_flown": rank,
                        "flown_sets": len(order),
                        "mach": " ".join(map(str, choice)),
                        "flown_worst_error_m": self.worst(choice),
                        **{
                            f"flown_worst_{s.case}_m": self.worst(choice, s.case)
                            for s in self.studied
                        },
                        "estimated_worst_error_m": estimate["worst_m"],
                        "estimated_without_cancelling_m": estimate["worst_bound_m"],
                        "rank_estimated": position[choice] + 1,
                        "of_all_sets": len(ranked),
                    }
                )
        return rows

    def flights(self) -> list[dict]:
        """mach_choice_flown.csv: one row per flight."""
        return [
            {
                "case": case,
                "mach": " ".join(map(str, choice)),
                "truth": truth,
                "flown_apogee_error_m": error,
            }
            for count in self.sets
            for choice in self.order(count)
            for case, truth, error in self.errors(choice)
        ]
