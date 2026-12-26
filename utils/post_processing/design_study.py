"""The steps of runs/post_processing/design_search.py on one case.

The search itself, and what MASS HELD CONSTANT means: utils/post_processing/design_search.py.
"""

from dataclasses import dataclass
from pathlib import Path

from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.load_case import load_case, read_toml
from utils.flight import monte_carlo
from utils.post_processing import cfd_curves, design_search
from utils.post_processing.conditions import conditions

FINE_STEP = 0.01  # s, the flight step of a case: every reported result is flown with it
SEARCHES = {
    "within_bounds": "best within the bounds",
    "as_built_limits": "best, present values also allowed",
}


class Problem:
    """A case with its bounds, and optionally a centre of mass and CFD points."""

    def __init__(self, case: str, cg: float | None, cfd: Path | None, bounds_file: Path):
        case_file = read_toml("cases", case)
        self.case, self.cg, self.cfd = case, cg, cfd
        self.scenario = load_case(case)
        self.geometry = self.scenario["rocket"]["geometry"]
        self.mass = self.scenario["rocket"]["dry_mass"]
        self.ceiling = case_file.get("max_apogee")
        self.settings = design_search.load_settings(bounds_file)
        self.options = self.settings["search"]
        self.present = design_search.design_values(self.geometry)
        motor = read_toml("motors", case_file["motor"])
        self.bounds = design_search.resolve_bounds(self.settings, self.geometry, motor["diameter"])
        self.outside = [
            name
            for name, (low, high) in self.bounds.items()
            if not low - 1e-9 <= self.present[name] <= high + 1e-9
        ]
        self.correction, self.synthetic = None, False
        if cfd:
            points = cfd_curves.read_points(cfd)
            self.correction = cfd_curves.fit(points, VehicleGeometry.model_validate(self.geometry))
            self.synthetic = points.synthetic
        # Without a centre of mass no static margin is asked for.
        self.min_margin, self.margin = None, None
        if cg is not None:
            self.min_margin = self.settings["constraints"]["min_static_margin_cal"]
            self.margin = self._spare_margin
        self._heights: dict[tuple, float] = {}
        self.base = self.fine_apogee(self.present)
        self.conditions = conditions(
            cg=cg,
            min_margin=self.min_margin,
            source=cfd,
            synthetic=self.synthetic,
            ceiling=self.ceiling,
            base=self.base,
            extra=("fin flutter NOT checked",),
        )

    def build(self, values: dict) -> dict:
        return design_search.design_scenario(self.scenario, values, self.correction)

    def shape(self, values: dict) -> dict:
        return design_search.with_design(self.geometry, values)

    def height(self, values: dict) -> float:
        """Apogee with the step of the search; flown once per design."""
        key = tuple(values.values())
        if key not in self._heights:
            step = self.options["max_step"]
            self._heights[key] = design_search.apogee(self.build(values), step)
        return self._heights[key]

    def fine_apogee(self, values: dict) -> float:
        return design_search.apogee(self.build(values), FINE_STEP)

    def static_margin(self, values: dict) -> float | str:
        """Calibres, or an empty cell without a centre of mass."""
        if self.cg is None:
            return ""
        return design_search.static_margin(self.shape(values), self.geometry, self.cg)

    def _spare_margin(self, change: dict) -> float:
        """Static margin above the minimum, with some variables changed."""
        return self.static_margin({**self.present, **change}) - self.min_margin


def one_at_a_time(problem: Problem) -> list[dict]:
    """sweep.csv: the apogee with one variable changed, the others as they are."""
    rows = design_search.sweep(
        problem.height, problem.present, problem.bounds, problem.options["sweep_points"]
    )
    for row in rows:
        row["static_margin_cal"] = problem.static_margin({row["variable"]: row["value"]})
        row["dry_mass_held_kg"] = problem.mass
    return rows


@dataclass(frozen=True)
class Choice:
    """Which variables are searched together, and what each gains alone."""

    gains: dict[str, float]  # m, best value within the bounds
    best_value: dict[str, float]
    searched: list[str]
    left_out: dict[str, str]  # variable -> why


def choose_variables(problem: Problem, rows: list[dict]) -> Choice:
    allowed = design_search.searchable(problem.bounds, problem.cg)
    gains, best_value = {}, {}
    for name in allowed:
        own = [r for r in rows if r["variable"] == name and r["within_bounds"]]
        top = max(own, key=lambda r: r["apogee_change_m"])
        gains[name], best_value[name] = top["apogee_change_m"], top["value"]
    searched, left_out = design_search.select_variables(
        problem.bounds,
        allowed,
        gains,
        problem.outside,
        problem.options["min_gain_m"],
        problem.options["max_variables"],
    )
    if problem.margin is not None:
        for name in set(left_out) & set(gains):
            if problem.margin({name: best_value[name]}) < 0:
                left_out[name] += "; that value is short of the static margin"
    return Choice(gains, best_value, searched, left_out)


def search_together(problem: Problem, choice: Choice) -> dict[str, design_search.Found]:
    """The best design within the bounds and, if the present rocket lies outside them, also with
    its present values allowed."""
    present, limits = problem.present, {"within_bounds": problem.bounds}
    if set(problem.outside) & set(choice.searched):
        limits["as_built_limits"] = {
            name: (min(low, present[name]), max(high, present[name]))
            for name, (low, high) in problem.bounds.items()
        }
    start = {**present, **{name: choice.best_value[name] for name in choice.searched}}
    return {
        label: design_search.search(
            problem.height,
            present,
            {name: bounds[name] for name in choice.searched},
            margin=problem.margin,
            other_starts=(start,),
        )
        for label, bounds in limits.items()
    }


def summary_rows(
    problem: Problem, designs: dict[str, dict], mass_step: float, rate: float | None
) -> list[dict]:
    """One row per design, flown with the step of the case. rate: m per `mass_step` kg."""
    rows = []
    for label, values in designs.items():
        flown = problem.fine_apogee(values)
        gain, shape = flown - problem.base, problem.shape(values)
        rows.append(
            {
                "design": label,
                "apogee_agl_m": flown,
                "gain_m": gain,
                "above_ceiling_m": (
                    "" if problem.ceiling is None else max(flown - problem.ceiling, 0.0)
                ),
                "mass_that_cancels_the_gain_kg": "" if rate is None else -mass_step * gain / rate,
                "x_cp_m": design_search.centre_of_pressure(shape),
                "static_margin_cal": problem.static_margin(values),
                "length_m": VehicleGeometry.model_validate(shape).total_length,
                "dry_mass_held_kg": problem.mass,
            }
        )
    return rows


def variable_rows(problem: Problem, choice: Choice, found: dict) -> list[dict]:
    """One row per variable: bounds, gain alone, value in every best design."""
    return [
        {
            "variable": name,
            "present_m": problem.present[name],
            "lower_m": low,
            "upper_m": high,
            "searched": name in choice.searched,
            "best_single_gain_m": choice.gains.get(name, ""),
            **{f"{label}_m": result.values[name] for label, result in found.items()},
            "left_out_because": choice.left_out.get(name, ""),
            "dry_mass_held_kg": problem.mass,
        }
        for name, (low, high) in problem.bounds.items()
    ]


def part_impulses(problem: Problem, designs: dict[str, dict]) -> dict[str, dict]:
    """{design: {part: drag impulse to apogee (N s)}}."""
    return {
        label: design_search.part_impulses(
            problem.scenario, values, problem.correction, FINE_STEP
        )
        for label, values in designs.items()
    }


def highest_mach(problem: Problem) -> float:
    """Of the present rocket's flight."""
    short, result = monte_carlo.to_apogee(problem.build(problem.present))
    return float(api.flight_history(short, result).mach.max())


def drag_curves(problem: Problem, designs: dict[str, dict]) -> dict[str, cfd_curves.Curves]:
    """c(M) of every design."""
    return {
        label: cfd_curves.curves(
            VehicleGeometry.model_validate(problem.shape(values)), problem.correction
        )
        for label, values in designs.items()
    }
