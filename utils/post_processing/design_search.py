"""Find the shape with the highest apogee: c(M) rebuilt from the geometry, the nominal case flown.

MASS IS HELD CONSTANT: a longer nose or tail and larger fins weigh more, and that is not counted.
Compare a gain with mass_exchange (metres lost per added mass).

How a change is applied:
- the fins keep the place of their trailing edge on the motor tube (they move with the nose);
- the tail cone is added behind the motor tube: its length changes the rocket's length;
- the centre of mass moves back with a longer nose and is otherwise unchanged;
- a CFD correction (utils/post_processing/cfd_curves.py) fitted on the present shape is applied
  unchanged.

LIMITS. Those of the drag build-up (utils/case/aerodynamics.py and
utils/post_processing/component_drag.py): no interference between parts, no flow separation,
coasting base drag during the burn, zero angle of attack. An optimum of the build-up is not an
optimum of the rocket. Static margin from the library's subsonic normal-force build-up. FIN
FLUTTER IS NOT CHECKED.
"""

import copy
import hashlib
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients
from scipy.optimize import minimize

from utils.flight import monte_carlo
from utils.post_processing import cfd_curves
from utils.case.aerodynamics import openrocket_cx
from utils.paths import CONFIG

BOUNDS_FILE = CONFIG / "design" / "bounds.toml"
# variable -> (part of the geometry table, its key)
VARIABLES = {
    "tail_length": ("tail_transition", "length"),
    "tail_aft_diameter": ("tail_transition", "aft_diameter"),
    "nose_length": ("nose", "length"),
    "fin_semispan": ("fins", "semispan"),
    "fin_root_chord": ("fins", "root_chord"),
    "fin_tip_chord": ("fins", "tip_chord"),
    "fin_sweep_length": ("fins", "sweep_length"),
    "fin_thickness": ("fins", "thickness"),
}
# The margin is the smallest over these (the build-up's normal force ends at Mach 1).
MARGIN_MACH = np.array([0.1, 0.3, 0.6, 0.9])
MAX_STEP = 0.05  # s; the apogee is within 0.6 m of the 0.01 s flight of a case


def load_settings(path=BOUNDS_FILE) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def resolve_bounds(settings: dict, geometry: dict, motor_diameter: float) -> dict:
    """{variable: (lower, upper)} of the variables this rocket has."""
    named = {"motor": motor_diameter}
    if "tail_transition" in geometry:
        named["fore"] = round(geometry["tail_transition"]["fore_diameter"] - 0.001, 6)
    bounds = {}
    for name, limits in settings["variables"].items():
        if VARIABLES[name][0] not in geometry:
            continue
        low, high = (named.get(limits[side], limits[side]) for side in ["lower", "upper"])
        if not low < high:
            raise ValueError(f"bounds of {name}: lower {low} is not below upper {high}")
        bounds[name] = (float(low), float(high))
    return bounds


def design_values(geometry: dict) -> dict[str, float]:
    """The present value of every variable."""
    return {
        name: float(geometry[part][key])
        for name, (part, key) in VARIABLES.items()
        if part in geometry
    }


def with_design(geometry: dict, values: dict) -> dict:
    """A copy of the geometry table with these variables; others stay."""
    changed = copy.deepcopy(geometry)
    for name, value in values.items():
        part, key = VARIABLES[name]
        changed[part][key] = float(value)
    moved = changed["nose"]["length"] - geometry["nose"]["length"]
    grown = changed["fins"]["root_chord"] - geometry["fins"]["root_chord"]
    changed["fins"]["station"] = geometry["fins"]["station"] + moved - grown
    return changed


def design_scenario(
    scenario: dict, values: dict, correction: cfd_curves.Correction | None = None
) -> dict:
    """A copy of the scenario with the changed shape and its c(M). Mass is unchanged."""
    old = scenario["rocket"]["geometry"]
    table = scenario["rocket"]["aero"]["params"]
    built = openrocket_cx(VehicleGeometry.model_validate(old), np.array(table["mach"]))
    if not np.allclose(table["cx"], built, rtol=1e-9, atol=0):
        raise ValueError(
            "the case does not fly the drag build-up of its geometry, so a changed geometry has "
            'no table: set aero = "openrocket" and give CFD points (--cfd) instead'
        )
    new = with_design(old, values)
    geometry = VehicleGeometry.model_validate(new)
    changed = cfd_curves.fly_with(scenario, cfd_curves.curves(geometry, correction))
    changed["rocket"].update(
        geometry=new,
        length=geometry.total_length,
        reference_area=geometry.reference_area,
        reference_diameter=geometry.reference_diameter,
    )
    return changed


def apogee(scenario: dict, max_step: float = MAX_STEP) -> float:
    """Apogee above ground (m) of the nominal flight."""
    return float(monte_carlo.to_apogee(scenario, max_step)[1].metrics["apogee_agl"])


def mass_exchange(scenario: dict, mass: float = 0.1, max_step: float = MAX_STEP) -> float:
    """Apogee change (m) from `mass` more dry mass (kg)."""
    heavier = copy.deepcopy(scenario)
    heavier["rocket"]["dry_mass"] += mass
    return apogee(heavier, max_step) - apogee(scenario, max_step)


def static_margin(geometry: dict, present: dict, cg: float) -> float:
    """Calibres between centre of pressure and centre of mass, the smallest over MARGIN_MACH.

    `cg` (m from the nose tip) belongs to the `present` geometry.
    """
    shape = VehicleGeometry.model_validate(geometry)
    x_cp = normal_force_coefficients(shape, MARGIN_MACH).x_cp
    moved = cg + geometry["nose"]["length"] - present["nose"]["length"]
    return float((x_cp.min() - moved) / shape.reference_diameter)


def centre_of_pressure(geometry: dict) -> float:
    """m from the nose tip, the foremost over MARGIN_MACH."""
    shape = VehicleGeometry.model_validate(geometry)
    return float(normal_force_coefficients(shape, MARGIN_MACH).x_cp.min())


def searchable(names, cg: float | None) -> list[str]:
    """Fins would shrink to nothing without a stability constraint, so they need a cg."""
    return [name for name in names if cg is not None or not name.startswith("fin_")]


def select_variables(
    bounds: dict,
    allowed: list,
    gains: dict,
    outside: list,
    min_gain: float,
    max_variables: int,
) -> tuple[list[str], dict[str, str]]:
    """(variables to search together, {every other variable: why it is left out}).

    Searched: the `max_variables` with the largest gain alone among those reaching `min_gain`,
    plus those the bounds force to change (`outside`).
    """
    worth = sorted(
        (n for n in allowed if gains[n] >= min_gain), key=lambda n: gains[n], reverse=True
    )
    matter = worth[:max_variables]
    # A variable that the bounds force to change has to be part of the search.
    searched = matter + [n for n in outside if n in allowed and n not in matter]
    # The best tail length goes with the change of diameter (the build-up's boattail rule), so
    # one at a time cannot show what the length is worth once the diameter moves.
    if "tail_aft_diameter" in searched and "tail_length" in allowed:
        if "tail_length" not in searched:
            searched.append("tail_length")

    left_out = {}
    for name in VARIABLES:
        if name in searched:
            continue
        if name not in bounds:
            left_out[name] = "no bounds in the file or the rocket has no such part"
        elif name not in allowed:
            left_out[name] = "centre of mass unknown: fins need --cg"
        elif gains[name] < min_gain:
            left_out[name] = f"alone gains at most {gains[name]:.1f} m (under {min_gain:g} m)"
        else:
            left_out[name] = (
                f"alone gains {gains[name]:.1f} m but at most {max_variables} variables are "
                "searched (those with larger gains)"
            )
    return searched, left_out


def run_name(cg: float | None, cfd: Path | None, bounds: Path) -> str:
    """The output folder of a search: the settings that change its results are in the name."""

    def tag(path: Path) -> str:
        # The content too: two files may share a name.
        return f"{path.stem}-{hashlib.sha256(path.read_bytes()).hexdigest()[:6]}"

    name = "design_search"
    if cg is not None:
        name += f"_cg{float(cg)!r}"
    if cfd is not None:
        name += f"_cfd-{tag(Path(cfd))}"
    if Path(bounds).resolve() != BOUNDS_FILE.resolve():
        name += f"_bounds-{tag(Path(bounds))}"
    return name


def sweep(height: Callable, present: dict, bounds: dict, points: int = 7) -> list[dict]:
    """Apogee change when one variable alone takes values across its bounds (and its present
    value, inside them or not)."""
    base = height(present)
    rows = []
    for name, (low, high) in bounds.items():
        values = np.linspace(low, high, points)
        # A grid point next to the present value adds nothing.
        keep = np.abs(values - present[name]) > 1e-9
        for value in sorted([*values[keep], present[name]]):
            rows.append(
                {
                    "variable": name,
                    "value": float(value),
                    "apogee_change_m": height({**present, name: float(value)}) - base,
                    "within_bounds": bool(low - 1e-9 <= value <= high + 1e-9),
                }
            )
    return rows


@dataclass(frozen=True)
class Found:
    values: dict
    height: float
    evaluations: int


def search(
    height: Callable,
    start: dict,
    bounds: dict,
    margin: Callable | None = None,
    other_starts: tuple = (),
) -> Found:
    """The highest `height(values)` over the variables in `bounds`, with margin(values) >= 0.

    SLSQP (scipy) from each start, then a step-halving search along the axes and their pairs
    from the best point, which also settles on the kinks of the build-up. Only values inside the
    bounds are evaluated. A local search: it can miss a better design elsewhere.
    """
    names = list(bounds)
    low = np.array([bounds[n][0] for n in names])
    span = np.array([bounds[n][1] for n in names]) - low
    heights: dict[tuple, float] = {}
    best: list = [None, -np.inf]

    def values_of(unit):
        x = low + np.clip(unit, 0.0, 1.0) * span
        return {**start, **{n: float(v) for n, v in zip(names, x, strict=True)}}

    def room(unit) -> float:
        return 0.0 if margin is None else margin(values_of(unit))

    def evaluate(unit) -> float:
        unit = np.clip(unit, 0.0, 1.0)
        key = tuple(np.round(unit, 7))
        if key not in heights:
            heights[key] = height(values_of(unit))
        if heights[key] > best[1] and room(unit) >= -1e-9:
            best[0], best[1] = unit.copy(), heights[key]
        return heights[key]

    for first in [start, *other_starts]:
        unit = np.clip((np.array([first[n] for n in names]) - low) / span, 0.0, 1.0)
        constraints = [] if margin is None else [{"type": "ineq", "fun": room}]
        minimize(
            lambda u: -evaluate(u),
            unit,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(names),
            constraints=constraints,
            options={"eps": 0.01, "ftol": 1e-4, "maxiter": 25},
        )
        evaluate(unit)
    if best[0] is None:
        raise ValueError("no design inside the bounds meets the constraint")

    # Single axes; near the constraint also pairs, so that it can slide along it (they are many
    # flights, so only there).
    axes = np.eye(len(names))
    single = [s * a for a in axes for s in (1.0, -1.0)]
    paired = [
        s * a + t * b
        for i, a in enumerate(axes)
        for b in axes[i + 1 :]
        for s in (1.0, -1.0)
        for t in (1.0, -1.0)
    ]
    step = 0.1
    while step > 0.004:
        before = best[1]
        near = margin is not None and room(best[0]) < 0.25  # calibres
        for direction in single + paired if near else single:
            unit = np.clip(best[0] + step * direction, 0.0, 1.0)
            if room(unit) >= -1e-9:
                evaluate(unit)
        if best[1] <= before + 0.05:  # less than 5 cm of apogee: a finer step
            step /= 2
    return Found(values_of(best[0]), float(best[1]), len(heights))


def part_impulses(
    scenario: dict,
    values: dict,
    correction: cfd_curves.Correction | None = None,
    max_step: float = MAX_STEP,
) -> dict[str, float]:
    """{part: drag impulse to apogee (N s)} of the design."""
    changed = design_scenario(scenario, values, correction)
    geometry = VehicleGeometry.model_validate(changed["rocket"]["geometry"])
    table = cfd_curves.curves(geometry, correction)
    short, result = monte_carlo.to_apogee(changed, max_step)
    history = api.flight_history(short, result)
    up = history.t <= result.metrics["apogee_time"]
    force = history.dynamic_pressure[up] * geometry.reference_area
    return {
        name: float(
            np.trapezoid(force * np.interp(history.mach[up], table.mach, curve), history.t[up])
        )
        for name, curve in table.parts.items()
    }
