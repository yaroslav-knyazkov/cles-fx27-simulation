"""Required air brake size: Algorithm 2 of the report, for one state of the coast.

The brake is fully open at once from the state x_k (no opening time), as in the report, so these
are minimum areas. K is found so that the apogee equals the target:
    linearised  c = c0 + cM (M - M0) + K c_b       without brake K = 0, A_b = K A
    split       c = c_frame(M) + K c_b             without brake K = 0, A_b = K A
    coupled     c = K c_ref(M)                     without brake K = 1,
                                                   A_b = (K - 1) c_ref(M_k) A / c_b
M0 is the Mach number of the nominal flight at the earliest allowed opening moment.
"""

import math

import numpy as np
from scipy.optimize import brentq

from utils.flight.coast import Coast, linearised_body
from utils.flight.opening import state_at

MODELS = ["linearised", "split", "coupled"]
CURVE_STEP = 0.25  # s, spacing of the states of the K_req(t) curve
LARGEST_AREA = 20.0  # times the reference area: more than this counts as unreachable


class DragModel:
    """c_fx(K) of one of the three models of the report, for one rocket."""

    def __init__(self, name: str, coast: Coast, mach_0: float, c_b):
        """c_b: a number, or a function of the Mach number."""
        self.name, self.coast, self.c_b = name, coast, c_b
        self.closed = 1.0 if name == "coupled" else 0.0  # K without air brakes
        # None: the rocket's own c(M)
        self.body = linearised_body(coast, mach_0) if name == "linearised" else None

    def apogee(self, state, scale: float) -> float:
        """Apogee from state (h, vx, vz) with the size K = scale."""
        if self.name == "coupled":
            return self.coast.apogee(*state, brake_cd=0.0, body_scale=scale)
        if callable(self.c_b):
            brake_cd = lambda mach: scale * self.c_b(mach)  # noqa: E731
        else:
            brake_cd = scale * self.c_b
        return self.coast.apogee(*state, extension=1.0, brake_cd=brake_cd, body=self.body)

    def c_b_at(self, state) -> float:
        """c_b at the Mach number of the state."""
        return self.c_b(self.coast.mach(*state)) if callable(self.c_b) else self.c_b

    def required_scale(self, state, target: float) -> float:
        """K_req: `closed` if no brake is needed, NaN if no size up to the largest reaches it."""

        def miss(scale):
            return self.apogee(state, scale) - target

        if miss(self.closed) <= 0.0:
            return self.closed
        if self.name == "coupled":  # K c_ref - c_ref = LARGEST_AREA c_b
            largest = 1.0 + LARGEST_AREA * self.c_b_at(state) / self.coast.body(self.coast.mach(*state))
        else:
            largest = LARGEST_AREA
        # Grow the size step by step: trying the largest first would brake a Mach 2 flight so
        # hard that the coast's time step is too coarse for it.
        low, growth = self.closed, 0.25
        while True:
            high = min(self.closed + growth, largest)
            if miss(high) <= 0.0:
                return brentq(miss, low, high, xtol=1e-6)
            if high >= largest:
                return math.nan
            low, growth = high, 2.0 * growth

    def extra_cd(self, scale: float, state) -> float:
        """c_req,brake: the brake's part of the drag coefficient, on the reference area."""
        if self.name == "coupled":
            return (scale - 1.0) * self.coast.body(self.coast.mach(*state))
        return scale * self.c_b_at(state)


def area_cm2(extra_cd, reference_area: float, c_b: float):
    """A_b = c_req,brake A / c_b, in cm^2."""
    return extra_cd * reference_area / c_b * 1e4


def required_area(drag: DragModel, state, target: float) -> tuple[float, float]:
    """(c_req,brake, A_b in cm^2) from the state; NaN if the target cannot be reached."""
    scale = drag.required_scale(state, target)
    if math.isnan(scale):
        return math.nan, math.nan
    extra = drag.extra_cd(scale, state)
    return extra, area_cm2(extra, drag.coast.area, drag.c_b_at(state))


def area_curve(drags: list[DragModel], states: dict, first: int, target: float) -> dict:
    """Columns t_s, height_m and area_<model>_cm2 from the earliest moment while h < h_t."""
    rows = {"t_s": [], "height_m": []} | {f"area_{d.name}_cm2": [] for d in drags}
    next_time = states["t"][first]
    for i in range(first, states["t"].size):
        t, h = states["t"][i], states["h"][i]
        if h >= target or states["vz"][i] <= 0.0:
            break
        if t < next_time - 1e-6:
            continue
        next_time += CURVE_STEP
        rows["t_s"].append(float(t))
        rows["height_m"].append(float(h))
        state = state_at(states, i)
        for drag in drags:
            rows[f"area_{drag.name}_cm2"].append(required_area(drag, state, target)[1])
    return rows


def latest_opening(t: np.ndarray, areas: np.ndarray, area: float) -> float:
    """The last time at which `area` is still enough (areas: required, over t). NaN if never."""
    areas = np.where(np.isnan(areas), np.inf, areas)
    enough = np.nonzero(areas <= area)[0]
    if enough.size == 0:
        return math.nan
    i = int(enough[-1])
    if i + 1 == t.size or not np.isfinite(areas[i + 1]):
        return float(t[i])
    return float(t[i] + (area - areas[i]) / (areas[i + 1] - areas[i]) * (t[i + 1] - t[i]))


def model_table(
    drags: list[DragModel], state, curve: dict, target: float, area: float
) -> list[dict]:
    """One row per drag model: the size needed from `state`, and how late `area` is enough."""
    times = np.array(curve["t_s"])
    rows = []
    for drag in drags:
        extra, needed = required_area(drag, state, target)
        latest = latest_opening(times, np.array(curve[f"area_{drag.name}_cm2"]), area)
        rows.append(
            {
                "model": drag.name,
                "c_req_brake": extra,
                "area_cm2": needed,
                "latest_opening_s": latest,
            }
        )
    return rows


def print_table(rows: list[dict], area: float) -> None:
    for row in rows:
        print(
            f"{row['model']:11s} c_req {row['c_req_brake']:.4f}  A_b {row['area_cm2']:.2f} cm^2  "
            f"latest opening with {area:.1f} cm^2: {row['latest_opening_s']:.2f} s"
        )
