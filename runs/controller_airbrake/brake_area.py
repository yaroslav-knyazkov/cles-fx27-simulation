"""Required air brake size (Algorithm 2 of the report) on the nominal flight and a Monte Carlo.

Run from the project folder: python -m runs.controller_airbrake.brake_area cs1 [--model planar] [--samples N]
                                                          [--area CM2]
Needs output/<case>/<model>/uncontrolled/ (run runs.uncontrolled.flight first).
Writes output/<case>/<model>/brake_area/.

With --model planar the powered flight is 2D. The coast after it is always the point mass of
utils/flight/coast.py, which starts from the 2D state (as in the report's Algorithm 2).

The brake is fully open at once from the state x_k (no opening time), as in the report, so these
are minimum areas. K is found so that the apogee equals the target:
    linearised  c = c0 + cM (M - M0) + K c_b       without brake K = 0, A_b = K A
    split       c = c_frame(M) + K c_b             without brake K = 0, A_b = K A
    coupled     c = K c_ref(M)                     without brake K = 1,
                                                   A_b = (K - 1) c_ref(M_k) A / c_b
M0 is the Mach number of the nominal flight at the earliest allowed opening moment.
"""

import argparse
import math

import matplotlib

matplotlib.use("Agg")  # write the file, open no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rocket_physics import api  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from utils.flight import monte_carlo  # noqa: E402
from utils.flight.coast import Coast, flight_states, linearised_body  # noqa: E402
from utils.case.load_case import (  # noqa: E402
    add_model_option,
    airframe_mass,
    get,
    load_case,
    read_toml,
)
from utils.output.results import run_folder, write_csv, write_table  # noqa: E402
from utils.case.target import target_apogee  # noqa: E402
from utils.case.uncertainty import add_uncertainties  # noqa: E402

MODELS = ["linearised", "split", "coupled"]
DEFAULT_BRAKE = "v1"  # if the case names no air brake
CURVE_STEP = 0.25  # s, spacing of the states of the K_req(t) curve
LARGEST_AREA = 20.0  # times the reference area: more than this counts as unreachable
ON_TARGET = 30.0  # m, an apogee this far above the target still counts as on it


class DragModel:
    """c_fx(K) of one of the three models of the report, for one rocket."""

    def __init__(self, name: str, coast: Coast, mach_0: float, c_b: float | None = None):
        self.name, self.coast = name, coast
        self.closed = 1.0 if name == "coupled" else 0.0  # K without air brakes
        self.body = None  # the rocket's own c(M)
        if name == "linearised":
            self.body = linearised_body(coast, mach_0)
        self.c_b = read_brake(DEFAULT_BRAKE)["drag_coefficient"] if c_b is None else c_b

    def apogee(self, state, scale: float) -> float:
        """Apogee from state (h, vx, vz) with the size K = scale."""
        if self.name == "coupled":
            return self.coast.apogee(*state, brake_cd=0.0, body_scale=scale)
        return self.coast.apogee(
            *state, extension=1.0, brake_cd=scale * self.c_b, body=self.body
        )

    def required_scale(self, state, target: float) -> float:
        """K_req: `closed` if no brake is needed, NaN if no size up to the largest reaches it."""

        def miss(scale):
            return self.apogee(state, scale) - target

        if miss(self.closed) <= 0.0:
            return self.closed
        if self.name == "coupled":  # K c_ref - c_ref = LARGEST_AREA c_b
            largest = 1.0 + LARGEST_AREA * self.c_b / self.coast.body(self.coast.mach(*state))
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
        return scale * self.c_b


def read_brake(name: str) -> dict:
    return read_toml("airbrakes", name)


def area_cm2(extra_cd, reference_area: float, c_b: float | None = None):
    """A_b = c_req,brake A / c_b, in cm^2."""
    if c_b is None:
        c_b = read_brake(DEFAULT_BRAKE)["drag_coefficient"]
    return extra_cd * reference_area / c_b * 1e4


def first_allowed(states: dict, burn_time: float, rules: dict) -> int | None:
    """Index of the first state at which the brake may open: after burnout and above
    `min_height` (m above ground, if the rules have one). None if the flight never gets there."""
    allowed = (states["t"] >= burn_time - 1e-6) & (states["h"] >= rules.get("min_height", 0.0))
    return int(np.argmax(allowed)) if allowed.any() else None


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


def state_at(states: dict, i: int) -> tuple[float, float, float]:
    return float(states["h"][i]), float(states["vx"][i]), float(states["vz"][i])


def required_area(drag: DragModel, state, target: float) -> tuple[float, float]:
    """(c_req,brake, A_b in cm^2) from the state; NaN if the target cannot be reached."""
    scale = drag.required_scale(state, target)
    if math.isnan(scale):
        return math.nan, math.nan
    extra = drag.extra_cd(scale, state)
    return extra, area_cm2(extra, drag.coast.area, drag.c_b)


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
        for drag in drags:
            rows[f"area_{drag.name}_cm2"].append(required_area(drag, state_at(states, i), target)[1])
    return rows


def sample_flight(scenario, index: int, burn_time: float, min_height: float):
    """Sample `index`: (its Coast, the state at the earliest opening moment, or None).

    The library flies the powered part only; the predictor does the rest.
    """
    sample = api.monte_carlo_sample(scenario, index).model_dump(mode="json")
    sample["integration"]["duration"] = burn_time
    result = api.run_simulation("flight", sample)
    states = flight_states(result, sample)
    coast = Coast(sample)
    state = state_at(states, -1)
    if state[0] < min_height:  # coast on, brake closed, up to the minimum height
        path = coast.trajectory(*state)
        above = np.nonzero(path["h"] >= min_height)[0]
        if above.size == 0:
            return coast, None, float(path["h"][-1])
        state = state_at(path, int(above[0]))
    return coast, state, coast.apogee(*state)


def monte_carlo_areas(
    case_name: str, scenario: dict, rules: dict, target: float, samples: int, area: float, c_b: float
) -> dict:
    """For each sample: apogee without brake, the area it needs (split model), and its apogee
    with `area` (cm^2) fully open from the earliest moment."""
    short, _ = monte_carlo.to_apogee(scenario)
    dispersed = api.validate(add_uncertainties(short, airframe_mass(case_name)))
    burn_time = scenario["motor"]["burn_time"]
    columns = {"sample": [], "apogee_free_m": [], "area_needed_cm2": [], "apogee_with_area_m": []}
    for index in range(samples):
        coast, state, free = sample_flight(
            dispersed, index, burn_time, rules.get("min_height", 0.0)
        )
        if state is None:
            needed, braked = 0.0, free
        else:
            drag = DragModel("split", coast, mach_0=0.0, c_b=c_b)
            needed = required_area(drag, state, target)[1]
            braked = drag.apogee(state, area * 1e-4 / coast.area)
        columns["sample"].append(index)
        columns["apogee_free_m"].append(free)
        columns["area_needed_cm2"].append(needed)
        columns["apogee_with_area_m"].append(braked)
    return {name: np.array(values) for name, values in columns.items()}


def monte_carlo_summary(flights: dict, target: float, area: float) -> dict:
    """Numbers over all samples. An unreachable flight counts as needing an infinite area."""
    needed = np.where(np.isnan(flights["area_needed_cm2"]), np.inf, flights["area_needed_cm2"])
    ordered = np.sort(needed)

    def percentile(q):  # "higher" keeps infinities valid: no interpolation between samples
        return float(np.percentile(ordered, q, method="higher"))

    above = flights["apogee_free_m"] > target
    error = flights["apogee_with_area_m"] - target
    over = error[above]  # fully open: what is left for the flights that needed braking
    return {
        "samples": needed.size,
        "share_no_brake": float((needed == 0.0).mean()),
        "share_unreachable": float(np.isinf(needed).mean()),
        "area_median_cm2": percentile(50),
        "area_p95_cm2": percentile(95),
        "area_p99_cm2": percentile(99),
        "area_max_cm2": float(ordered[-1]),
        "area_used_cm2": area,
        "share_needs_more_than_used": float((needed > area).mean()),
        "share_over_target_by_30_m": float((error > ON_TARGET).mean()),
        "worst_over_target_m": float(max(error.max(), 0.0)),
        "full_open_error_mean_m": float(over.mean()) if over.size else 0.0,
        "full_open_error_min_m": float(over.min()) if over.size else 0.0,
        "full_open_error_max_m": float(over.max()) if over.size else 0.0,
    }


def plot_curve(path, curve: dict, area: float, title: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for name, style in zip(MODELS, ["-", "--", ":"], strict=True):
        axis.plot(curve["t_s"], curve[f"area_{name}_cm2"], style, label=name)
    axis.axhline(area, color="gray", linewidth=1, label=f"{area:.1f} cm²")
    split = np.array(curve["area_split_cm2"])
    finite = split[np.isfinite(split)]
    if finite.size:  # the requirement grows without bound near h_t: cut the axis
        axis.set_ylim(0.0, max(5.0 * finite[0], 2.0 * area, 1.0))
    axis.set_title(title)
    axis.set_xlabel("opening time after ignition (s)")
    axis.set_ylabel("required brake area A_b (cm²)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_histogram(path, needed: np.ndarray, area: float, summary: dict, title: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.hist(needed[np.isfinite(needed)], bins=30)
    lines = {"median": summary["area_median_cm2"], "99th": summary["area_p99_cm2"], "used": area}
    for (label, value), style in zip(lines.items(), ["-", "--", ":"], strict=True):
        if math.isfinite(value):
            axis.axvline(value, color="black", linestyle=style, label=f"{label} {value:.1f} cm²")
    axis.set_title(title)
    axis.set_xlabel("required brake area, split model (cm²)")
    axis.set_ylabel("flights")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--area", type=float, help="brake area (cm^2) to check, default: v1's")
    add_model_option(parser)
    arguments = parser.parse_args()

    case = read_toml("cases", arguments.case)
    rules = get(case, "airbrake_rules", f"config/cases/{arguments.case}.toml")
    brake_name = case.get("airbrake", DEFAULT_BRAKE)
    brake = read_brake(brake_name)
    area = arguments.area if arguments.area is not None else brake["area_m2"] * 1e4
    scenario = load_case(arguments.case, arguments.model)
    model = scenario["dynamics"]
    target = target_apogee(arguments.case, model)

    short, result = monte_carlo.to_apogee(scenario, max_step=0.01)
    states = flight_states(result, short)
    first = first_allowed(states, scenario["motor"]["burn_time"], rules)
    if first is None:
        raise SystemExit(f"the nominal flight never reaches the opening height of {rules}")
    coast = Coast(scenario)
    start = state_at(states, first)
    mach_0 = coast.mach(*start)
    c_b = brake["drag_coefficient"]
    drags = [DragModel(name, coast, mach_0, c_b) for name in MODELS]

    table = []
    for drag in drags:
        extra, needed = required_area(drag, start, target)
        table.append({"model": drag.name, "c_req_brake": extra, "area_cm2": needed})
    curve = area_curve(drags, states, first, target)
    times = np.array(curve["t_s"])
    for row in table:
        areas = np.array(curve[f"area_{row['model']}_cm2"])
        row["latest_opening_s"] = latest_opening(times, areas, area)

    flights = monte_carlo_areas(
        arguments.case, scenario, rules, target, arguments.samples, area, c_b
    )
    summary = monte_carlo_summary(flights, target, area)
    nominal = {
        "target_apogee_m": target,
        "free_apogee_m": result.metrics["apogee_agl"],
        "opening_time_s": float(states["t"][first]),
        "opening_height_m": start[0],
        "mach_0": mach_0,
        "c_b": c_b,
        "brake": brake_name,
    }

    folder = run_folder(arguments.case, model, "brake_area")
    write_table(folder / "table.csv", table)
    write_csv(folder / "curve.csv", curve)
    write_table(folder / "nominal.csv", [nominal])
    write_csv(folder / "monte_carlo.csv", flights)
    write_table(folder / "summary.csv", [summary])
    title = f"{arguments.case}: brake area needed to reach {target:.0f} m (nominal flight)"
    plot_curve(folder / "area_over_time.png", curve, area, title)
    title = f"{arguments.case}: area needed by {arguments.samples} flights, open at the earliest"
    plot_histogram(
        folder / "area_histogram.png", flights["area_needed_cm2"], area, summary, title
    )

    for name, value in (nominal | summary).items():
        print(f"{name:28s} {value:.3f}" if isinstance(value, float) else f"{name:28s} {value}")
    for row in table:
        print(
            f"{row['model']:11s} c_req {row['c_req_brake']:.4f}  A_b {row['area_cm2']:.2f} cm^2  "
            f"latest opening with {area:.1f} cm^2: {row['latest_opening_s']:.2f} s"
        )
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
