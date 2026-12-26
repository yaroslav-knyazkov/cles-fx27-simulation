"""c(M) curves from a few CFD points: the theoretical curve is corrected, not replaced.

INPUT FILE (example: data/aerodynamics/cfd_points_example_SYNTHETIC.csv)

    # any comment lines
    # reference_area_m2 = 0.0050265        <- required: the area the cx values refer to
    part,mach,alpha_deg,cx
    total,0.3,0,0.55
    base,0.3,0,0.13

`part` is a name of utils/post_processing/component_drag.py (nose, forward_tube, mid_transition,
aft_tube, tail_transition, fins, base, launch_lug) or `total`. `alpha_deg` must be 0: the flight
has no angle of attack yet. The column is there so that a 3 x 3 (Mach, angle) set can be added.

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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.aerodynamics import CFD_FOLDER, MACH, openrocket_cx
from utils.post_processing import component_drag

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


# -- the points ----------------------------------------------------------------------------------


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


# -- the correction ------------------------------------------------------------------------------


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


# -- the corrected curves ------------------------------------------------------------------------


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
