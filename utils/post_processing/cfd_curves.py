"""c(M) curves from a few CFD points: the theoretical curve is corrected, not replaced.

INPUT FILE (example: data/aerodynamics/cfd_points_example_SYNTHETIC.csv)

    # any comment lines
    # reference_area_m2 = 0.0050265        <- required: the area the cx values refer to
    part,mach,alpha_deg,cx
    total,0.3,0,0.55
    base,0.3,0,0.13

`part` is a name of utils/post_processing/component_drag.py (nose, forward_tube, mid_transition, aft_tube,
tail_transition, fins, base, launch_lug) or `total`. `alpha_deg` must be 0: the flight has no
angle of attack yet. The column is there so that a 3 x 3 (Mach, angle) set can be added.

METHOD. At each CFD Mach number r = c_cfd / c_theory; r is linear between the points and held
constant outside them; curve(M) = r(M) c_theory(M). In output/<case>/<model>/cfd_curves/
methods.csv it is about as good as an additive correction (no clear winner) and better than
curves through the points alone.

RULES.
- Only `total` given: the one ratio scales every part.
- Some parts given: the others stay at theory, unless `total` is also given: then they share what
  is left of the total (one ratio; needs points at the same Mach numbers).
- All parts and `total` given: the parts are used, `total` is not.
- Near-zero theory: a ratio would blow up, so the difference d = c_cfd - c_theory is interpolated
  and held instead; the result is not let below zero. The rule goes by the smallest c_theory at a
  part's points: difference alone at RATIO_FLOOR / 2 and below, ratio alone at RATIO_FLOOR and
  above, a weighted mean of the two in between, so that the curve does not jump with the theory.
- Every Mach number outside a corrected part's points is marked extrapolated.
- cx must be finite and positive, for every part and the total (friction plus pressure of a part
  is drag). A part whose CFD value is zero or negative (pressure recovery) is left out of the
  file: it then stays at theory, or with `total` shares what is left of it.

LIMITS. Three points cannot show a transonic peak that lies between or beyond them: the curve then
has the theory's peak scaled, wherever the truth has it. The correction is fitted for one geometry;
applying it to a changed one assumes the CFD/theory ratio does not change with the shape.
"""

import copy
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.flight import monte_carlo
from utils.post_processing import component_drag
from utils.case.aerodynamics import CFD_FOLDER, MACH, openrocket_cx

EXAMPLE_FILE = CFD_FOLDER / "cfd_points_example_SYNTHETIC.csv"
TOTAL = "total"
PARTS = (
    "nose",
    "forward_tube",
    "mid_transition",
    "aft_tube",
    "tail_transition",
    "fins",
    "base",
    "launch_lug",
)
COLUMNS = ["part", "mach", "alpha_deg", "cx"]
# At the reference area; the whole rocket is about 0.5.
RATIO_FLOOR = 0.01
# At the rocket's reference area: several times any rocket, so a wrong area or unit.
MAX_CX = 3.0
METHODS = ("ratio", "additive", "linear", "quadratic", "theory")


@dataclass(frozen=True)
class CfdPoints:
    """The points of one file: part name -> (mach ascending, cx) at `reference_area` (m^2)."""

    reference_area: float
    parts: dict[str, tuple[np.ndarray, np.ndarray]]
    synthetic: bool = False  # the file says it is not CFD data


def _check_value(where: str, part: str, mach: float, cx: float) -> None:
    if not (np.isfinite(mach) and mach > 0):
        raise ValueError(f"{where}: {part}: mach must be a finite number > 0, got {mach}")
    if not (np.isfinite(cx) and cx > 0):
        raise ValueError(
            f"{where}: {part} at Mach {mach}: cx must be a finite positive number, got {cx}. "
            "Leave out a part without positive drag: it stays at theory or shares the total"
        )


def read_points(path: Path) -> CfdPoints:
    """Read and check a CFD points file (format in the module docstring)."""
    if not path.is_file():
        raise FileNotFoundError(f"CFD points not found: {path}")
    area, rows = None, []
    synthetic = "SYNTHETIC" in path.name.upper()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("#"):
            synthetic = synthetic or "SYNTHETIC" in line.upper()
            key, _, value = line.lstrip("# ").partition("=")
            if key.strip() == "reference_area_m2":
                area = float(value)
        elif line:
            rows.append([cell.strip() for cell in line.split(",")])
    if area is None or not (np.isfinite(area) and area > 0):
        raise ValueError(f"{path}: a line '# reference_area_m2 = <m^2>' is needed")
    if not rows or rows[0] != COLUMNS:
        raise ValueError(f"{path}: the column line must be '{','.join(COLUMNS)}'")

    found: dict[str, dict[float, float]] = {}
    for row in rows[1:]:
        if len(row) != len(COLUMNS):
            raise ValueError(f"{path}: {len(COLUMNS)} values expected, got {row}")
        part, mach, alpha, cx = row[0], float(row[1]), float(row[2]), float(row[3])
        if part != TOTAL and part not in PARTS:
            raise ValueError(f"{path}: unknown part '{part}'; known: {[TOTAL, *PARTS]}")
        if alpha != 0.0:
            raise NotImplementedError(
                f"{path}: alpha_deg = {alpha}: the flight has no angle of attack yet, "
                "only alpha_deg = 0 can be used"
            )
        _check_value(str(path), part, mach, cx)
        if mach in found.setdefault(part, {}):
            raise ValueError(f"{path}: {part} at Mach {mach} is given twice")
        found[part][mach] = cx
    if not found:
        raise ValueError(f"{path}: no points")

    parts = {}
    for part, values in found.items():
        mach = np.array(sorted(values))
        parts[part] = (mach, np.array([values[m] for m in mach]))
    return CfdPoints(area, parts, synthetic)


def theory_parts(geometry: VehicleGeometry, mach: np.ndarray) -> dict[str, np.ndarray]:
    """{part: c_theory(M)}, friction plus pressure, at the rocket's reference area."""
    split = component_drag.part_coefficients(geometry, mach)
    return {name: c["friction"] + c["pressure"] for name, c in split.items()}


@dataclass(frozen=True)
class Group:
    """One correction, shared by the parts in `names`."""

    names: tuple[str, ...]
    mach: np.ndarray  # the CFD points
    kind: str  # "ratio", "additive" or "blend"
    values: np.ndarray  # r (ratio) or d (additive, blend) at `mach`
    ratios: np.ndarray | None = None  # r at `mach`, blend only
    weight: float = 0.0  # of the ratio, blend only


@dataclass(frozen=True)
class Correction:
    groups: tuple[Group, ...]

    def apply(self, theory: dict[str, np.ndarray], mach: np.ndarray) -> dict[str, np.ndarray]:
        """The corrected parts from the theoretical ones (of this or a changed geometry)."""
        parts = dict(theory)
        for group in self.groups:
            value = np.interp(mach, group.mach, group.values)  # held outside the points
            if group.kind == "ratio":
                for name in group.names:
                    parts[name] = value * theory[name]
                continue
            whole = np.sum([theory[name] for name in group.names], axis=0)
            target = np.maximum(whole + value, 0.0)
            for name in group.names:
                # One part: the difference itself. Several: shared by their theory.
                share = (
                    1.0
                    if len(group.names) == 1
                    else np.divide(theory[name], whole, out=np.zeros_like(whole), where=whole > 0)
                )
                parts[name] = target * share
            if group.kind == "blend":
                ratio = np.interp(mach, group.mach, group.ratios)
                for name in group.names:
                    by_ratio = ratio * theory[name]
                    parts[name] = group.weight * by_ratio + (1 - group.weight) * parts[name]
        return parts

    def extrapolated(self, mach: np.ndarray) -> np.ndarray:
        """True where any correction is held rather than interpolated."""
        mask = np.zeros(np.shape(mach), dtype=bool)
        for group in self.groups:
            mask |= (mach < group.mach[0] - 1e-9) | (mach > group.mach[-1] + 1e-9)
        return mask

    def covered(self) -> tuple[float, float]:
        """The Mach range every correction has points around."""
        return (
            float(max(group.mach[0] for group in self.groups)),
            float(min(group.mach[-1] for group in self.groups)),
        )

    def extrapolated_ranges(self, low: float, high: float) -> list[tuple[float, float]]:
        """The parts of [low, high] that are outside the CFD points."""
        first, last = self.covered()
        ranges = []
        if low < first - 1e-9:
            ranges.append((round(float(low), 3), round(float(min(first, high)), 3)))
        if high > last + 1e-9:
            ranges.append((round(float(max(last, low)), 3), round(float(high), 3)))
        return ranges


def _group(
    names: tuple[str, ...], mach: np.ndarray, cfd: np.ndarray, theory: np.ndarray, method: str
) -> Group:
    weight = 0.0
    if method == "ratio":
        weight = float(np.clip(2 * np.min(theory) / RATIO_FLOOR - 1, 0.0, 1.0))
    if weight == 1.0:
        return Group(names, mach, "ratio", cfd / theory)
    if weight == 0.0:
        return Group(names, mach, "additive", cfd - theory)
    return Group(names, mach, "blend", cfd - theory, cfd / theory, weight)


def fit_parts(
    parts: dict, theory_at: Callable[[str, np.ndarray], np.ndarray], method: str = "ratio"
) -> list[Group]:
    """One correction per listed part. `theory_at(name, mach)` is the theoretical curve."""
    return [
        _group((name,), mach, cx, theory_at(name, mach), method)
        for name, (mach, cx) in parts.items()
    ]


def fit(points: CfdPoints, geometry: VehicleGeometry, method: str = "ratio") -> Correction:
    """The correction of `geometry`'s theoretical curves that goes through the CFD points."""
    if method not in ("ratio", "additive"):
        raise ValueError(f"method must be 'ratio' or 'additive', got {method!r}")
    scale = points.reference_area / geometry.reference_area
    parts = {name: (mach, scale * cx) for name, (mach, cx) in points.parts.items()}
    total = parts.pop(TOTAL, None)
    present = list(theory_parts(geometry, np.array([0.5])))
    absent = sorted(set(parts) - set(present))
    if absent:
        raise ValueError(f"CFD points for {absent}, but the rocket has only {present}")
    for part, (mach, cx) in points.parts.items():
        for m, value in zip(mach, cx, strict=True):
            _check_value("CFD points", part, m, value)
            if scale * value > MAX_CX:
                raise ValueError(
                    f"CFD points: {part} at Mach {m}: cx = {scale * value:g} at the rocket's "
                    f"reference area is too large (over {MAX_CX:g}): check reference_area_m2"
                )

    def theory_at(name: str, mach: np.ndarray) -> np.ndarray:
        return theory_parts(geometry, mach)[name]

    groups = fit_parts(parts, theory_at, method)
    rest = tuple(name for name in present if name not in parts)
    if total is not None and rest:
        mach, cx = total
        theory = theory_parts(geometry, mach)
        listed = np.zeros_like(mach)
        for name, (part_mach, part_cx) in parts.items():
            if not np.all(np.isin(mach, part_mach)):
                raise ValueError(
                    f"'total' and '{name}' must have points at the same Mach numbers: the other "
                    "parts get what is left of the total"
                )
            listed += part_cx[np.searchsorted(part_mach, mach)]
        remainder = cx - listed
        if np.any(remainder <= 0):
            raise ValueError("the listed parts are not smaller than 'total' at every Mach number")
        whole = np.sum([theory[name] for name in rest], axis=0)
        groups.append(_group(rest, mach, remainder, whole, method))
    return Correction(tuple(groups))


@dataclass(frozen=True)
class Curves:
    mach: np.ndarray
    parts: dict[str, np.ndarray]
    cx: np.ndarray
    extrapolated: np.ndarray  # bool, same length as mach


def table_mach(correction: Correction) -> np.ndarray:
    """The library's grid with the CFD points added, so that the table goes through them."""
    return np.unique(np.concatenate([MACH, *(group.mach for group in correction.groups)]))


def curves(
    geometry: VehicleGeometry, correction: Correction | None, mach: np.ndarray | None = None
) -> Curves:
    """The corrected curves of `geometry`; without a correction, the build-up itself."""
    if mach is None:
        mach = MACH if correction is None else table_mach(correction)
    mach = np.asarray(mach, dtype=float)
    theory = theory_parts(geometry, mach)
    if correction is None:
        # The total from the build-up itself: bit for bit what a case flies.
        return Curves(mach, theory, openrocket_cx(geometry, mach), np.zeros(mach.shape, bool))
    parts = correction.apply(theory, mach)
    return Curves(mach, parts, np.sum(list(parts.values()), axis=0), correction.extrapolated(mach))


def fly_with(scenario: dict, table: Curves) -> dict:
    """A copy of the scenario that flies with this c(M) table."""
    flown = copy.deepcopy(scenario)
    flown["rocket"]["aero"] = {
        "name": "tabulated",
        "params": {"mach": table.mach.tolist(), "cx": table.cx.tolist()},
    }
    return flown


def write_mach_cx(path: Path, table: Curves, note: str = "") -> None:
    """The `mach,cx` file that a rocket config with aero = "cfd" reads. `note` goes into a
    comment line under the header, which the reader of that file skips."""
    rows = [f"{m:.6g},{c:.8g}" for m, c in zip(table.mach, table.cx, strict=True)]
    comment = [f"# {note}"] if note else []
    path.write_text("\n".join(["mach,cx", *comment, *rows]) + "\n")


# -- what a result rests on: said in every file and figure ---------------------------------------


def conditions(
    *,
    cg: float | None = None,
    min_margin: float | None = None,
    source: Path | None = None,
    synthetic: bool = False,
    ceiling: float | None = None,
    base: float | None = None,
    extra: tuple[str, ...] = (),
) -> str:
    """One line without commas, for a CSV cell or a figure footer.

    `source` is the CFD points file, `base` the present rocket's apogee (to say if it is already
    above the `ceiling`), both in the units of the case (m).
    """
    parts = ["mass held constant"]
    if cg is None:
        parts.append("stability NOT checked (no CG)")
    else:
        asked = "" if min_margin is None else f" (search asks at least {min_margin:g} cal)"
        parts.append(f"static margin computed with CG {cg:g} m from the nose tip{asked}")
    if source is None:
        parts.append("drag: theory (build-up; no CFD data)")
    else:
        name = source.name.replace(",", " ")
        kind = (
            f"SYNTHETIC file {name} (NOT CFD data)"
            if synthetic
            else f"CFD file {name} (not verified here)"
        )
        parts.append(f"drag: theory corrected to {kind}")
    parts.append("base drag: coasting value also while the motor burns")
    if ceiling is not None:
        above = ""
        if base is not None and base > ceiling:
            above = f" (present rocket reaches {base:.0f} m: already above it)"
        parts.append(f"ceiling {ceiling:.0f} m above ground{above}")
    return "; ".join([*parts, *extra])


def stamp(figure, text: str) -> float:
    """Write the conditions at the foot of a matplotlib figure; returns the height it takes, as
    a share of the figure, to keep free in the layout."""
    width, height = figure.get_size_inches()
    lines = textwrap.wrap(
        text, int(width * 15), break_on_hyphens=False, break_long_words=False
    )
    figure.text(0.5, 0.005, "\n".join(lines), ha="center", va="bottom", fontsize=8)
    return 0.005 + len(lines) * 8 * 1.35 / 72 / height


def flight_extrapolation(correction: Correction, t: np.ndarray, mach: np.ndarray) -> dict:
    """How much of a flight (times and Mach numbers) used a held correction.

    Below the lowest point counts too: that is every lift-off and the end of the climb.
    """
    outside = correction.extrapolated(mach).astype(float)
    return {
        "mach_min": float(mach.min()),
        "mach_max": float(mach.max()),
        "time_share": float(np.trapezoid(outside, t) / (t[-1] - t[0])),
        "ranges": correction.extrapolated_ranges(float(mach.min()), float(mach.max())),
    }


# -- how good is each way of drawing a curve from a few points ----------------------------------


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


# -- which Mach numbers to run ------------------------------------------------------------------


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
    The truths are invented: this ranks choices, it does not predict the error of real CFD.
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
