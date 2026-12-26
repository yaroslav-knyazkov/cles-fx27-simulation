"""Drag of each part of the rocket, c(M) = sum of c_i(M) at the reference area, and along a flight.

The parts are nose, forward tube, mid transition, aft tube, tail transition, fins, base and launch
lug (only those present), each with its friction and pressure drag, from the terms of the
library's OpenRocket-style build-up. A prototype: it belongs in the library later.

Limits:
- Those of utils/case/aerodynamics.py (sea-level Reynolds number, coasting, zero angle of attack).
- The build-up has no interference between parts: a part's drag is its own term only, and
  changing one part's c(M) does not change another's.
- Friction is shared by wetted area with one skin friction coefficient for the whole rocket, so
  no part knows where it sits along the flow. The library takes a cone's area for any nose shape.
- "base" is the aft-most disk and any step ahead of the tail; "launch_lug" is the parasitic term.
- A flown table (e.g. CFD) that is not the build-up times a constant keeps the build-up's parts
  unchanged and puts the whole difference in an "unassigned" part, which can be negative.
- Base drag is the coasting value also during the burn.
- An air brake's drag (from the flight) is one part of its own; it is zero while closed.
- Drag up to apogee only: parachutes and tumbling after it are not described.
"""

import copy
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.buildup import drag_buildup
from rocket_physics.models.aerodynamics.openrocket.flow import FlowReference
from rocket_physics.models.aerodynamics.openrocket.transitions import transition_pressure_cd

from utils.flight import monte_carlo
from utils.case.aerodynamics import DENSITY, SPEED_OF_SOUND, VISCOSITY
from utils.case.uncertainty import add_uncertainties

UNASSIGNED = "unassigned"
AIR_BRAKE = "air_brake"  # a part of the flight's drag, not of c(M): the ranking does not vary it
# A flown table within this relative spread of build-up x constant counts as scaled.
SCALE_RTOL = 1e-9
# Fine step for the ranking: the apogee differences are a few metres.
RANKING_MAX_STEP = 0.01  # s


def wetted_areas(geometry: VehicleGeometry) -> dict[str, float]:
    """Wetted area (m^2) of each body part and of both sides of the fins, as the library does."""

    def frustum(fore: float, aft: float, length: float) -> float:
        return math.pi * (fore + aft) / 2 * math.hypot(length, (fore - aft) / 2)

    areas = {}
    nose = geometry.nose
    radius = nose.base_diameter / 2
    areas["nose"] = math.pi * radius * math.hypot(radius, nose.length)
    for name in ["forward_tube", "mid_transition", "aft_tube", "tail_transition"]:
        part = getattr(geometry, name)
        if part is None:
            continue
        if name.endswith("tube"):
            areas[name] = math.pi * part.diameter * part.length
        else:
            areas[name] = frustum(part.fore_diameter, part.aft_diameter, part.length)
    areas["fins"] = geometry.wetted_area_fins
    return areas


def part_coefficients(geometry: VehicleGeometry, mach: np.ndarray) -> dict[str, dict]:
    """{part: {"friction": c(M), "pressure": c(M)}}, all at the reference area."""
    mach = np.asarray(mach, dtype=float)
    flow = FlowReference.explicit(
        density=DENSITY,
        speed_of_sound=SPEED_OF_SOUND,
        dynamic_viscosity=VISCOSITY,
        reference_length=geometry.total_length,
    )
    terms = drag_buildup(geometry, flow, mach)

    # Friction (3.85): each area times its own form factor.
    areas = wetted_areas(geometry)
    body_factor = 1.0 + 1.0 / (2.0 * geometry.fineness_ratio)
    fin_factor = 1.0 + 2.0 * geometry.fins.thickness / geometry.mean_aerodynamic_chord
    weights = {
        name: area * (fin_factor if name == "fins" else body_factor)
        for name, area in areas.items()
    }
    whole = sum(weights.values())

    zero = np.zeros_like(mach)
    pressure = {"nose": terms.nose_pressure, "fins": terms.fin_pressure}
    for name in ["mid_transition", "tail_transition"]:
        transition = getattr(geometry, name)
        if transition is not None:
            pressure[name] = transition_pressure_cd(transition, geometry, mach)[0]
    parts = {
        name: {
            "friction": terms.friction * weight / whole,
            "pressure": pressure.get(name, zero).copy(),
        }
        for name, weight in weights.items()
    }
    parts["base"] = {"friction": zero.copy(), "pressure": terms.base + terms.base_step}
    if geometry.launch_lug is not None:
        parts["launch_lug"] = {"friction": zero.copy(), "pressure": terms.parasitic}
    return parts


def split_table(geometry: VehicleGeometry, mach, cx) -> dict:
    """The flown c(M) table split into parts, on the table's own Mach numbers.

    Returns "parts", "friction", "pressure" (name -> c) and "factor": the constant the table is
    of the build-up, or None if it is not one (then "parts" has an "unassigned" entry).
    """
    mach, cx = np.asarray(mach, dtype=float), np.asarray(cx, dtype=float)
    split = part_coefficients(geometry, mach)
    total = np.sum([c["friction"] + c["pressure"] for c in split.values()], axis=0)
    ratio = cx / total
    factor = float(ratio.mean()) if np.allclose(ratio, ratio[0], rtol=SCALE_RTOL, atol=0) else None
    scale = 1.0 if factor is None else factor
    friction = {name: scale * c["friction"] for name, c in split.items()}
    pressure = {name: scale * c["pressure"] for name, c in split.items()}
    parts = {name: friction[name] + pressure[name] for name in split}
    if factor is None:
        parts[UNASSIGNED] = cx - total
    return {"parts": parts, "friction": friction, "pressure": pressure, "factor": factor}


def flown_table(scenario: dict) -> tuple[VehicleGeometry, np.ndarray, np.ndarray]:
    """The geometry and the flown c(M) table of a scenario dict."""
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    aero = scenario["rocket"]["aero"]["params"]
    return geometry, np.array(aero["mach"]), np.array(aero["cx"])


def flight_drag(scenario: dict, result, nominal_cx: np.ndarray | None = None) -> dict:
    """Drag (N) of each part at the flight's samples up to apogee.

    Returns "t", "height", "mach", "dynamic_pressure", "drag" (the flight's total: body and air
    brake), "parts" (name -> N), "friction", "pressure" (name -> N) and "factor" (see
    split_table). A scenario with an air brake has an "air_brake" part, zero while it is closed.

    `nominal_cx`: for a Monte Carlo sample, the table the sample's "cx" is a multiple of. The
    split is that of the nominal table times the sample's factor, so a CFD table's "unassigned"
    part is scaled like the others.
    """
    geometry, table_mach, table_cx = flown_table(scenario)
    scale = 1.0
    if nominal_cx is not None:
        ratio = table_cx / nominal_cx
        if not np.allclose(ratio, ratio[0], rtol=SCALE_RTOL, atol=0):
            raise ValueError("the flown c(M) table is not the nominal one times a factor")
        scale, table_cx = float(ratio.mean()), nominal_cx
    split = split_table(geometry, table_mach, table_cx)
    history = api.flight_history(scenario, result)
    up = history.t <= result.metrics["apogee_time"]
    mach = history.mach[up]
    force = scale * history.dynamic_pressure[up] * scenario["rocket"]["reference_area"]

    def newtons(curves: dict) -> dict:
        return {name: force * np.interp(mach, table_mach, c) for name, c in curves.items()}

    parts = newtons(split["parts"])
    total = history.drag[up]
    if scenario.get("airbrake") is not None:
        parts[AIR_BRAKE] = history.actuator_force[up]
        total = total + parts[AIR_BRAKE]
    factor = split["factor"]
    return {
        "t": history.t[up],
        "height": history.height[up],
        "mach": mach,
        "dynamic_pressure": history.dynamic_pressure[up],
        "drag": total,
        "parts": parts,
        "friction": newtons(split["friction"]),
        "pressure": newtons(split["pressure"]),
        "factor": None if factor is None else scale * factor,
    }


def impulse(t: np.ndarray, force: np.ndarray) -> float:
    """Integral of the force over time (N s)."""
    return float(np.trapezoid(force, t))


def ranking(scenario: dict, change: float = 0.1, max_step: float = RANKING_MAX_STEP) -> list[dict]:
    """Apogee change when one part's c(M) alone is 10 % (`change`) lower or higher, nominal flight.

    One row per part, largest gain first. The "unassigned" part is not varied. With a CFD table
    the change is that fraction of the build-up's estimate of the part.
    """
    geometry, table_mach, table_cx = flown_table(scenario)
    split = split_table(geometry, table_mach, table_cx)
    short, nominal = monte_carlo.to_apogee(scenario, max_step)
    drag = flight_drag(short, nominal)
    apogee = nominal.metrics["apogee_agl"]
    total_impulse = impulse(drag["t"], drag["drag"])

    def apogee_with(cx: np.ndarray) -> float:
        varied = copy.deepcopy(short)
        varied["rocket"]["aero"]["params"]["cx"] = cx.tolist()
        # A little more time than the nominal flight: less drag means a later apogee.
        return api.run_simulation("flight", varied).metrics["apogee_agl"]

    rows = []
    for name, curve in split["parts"].items():
        if name == UNASSIGNED:
            continue
        gain = apogee_with(table_cx - change * curve) - apogee
        loss = apogee_with(table_cx + change * curve) - apogee
        percent = round(100 * change)
        rows.append(
            {
                "part": name,
                "drag_impulse_Ns": impulse(drag["t"], drag["parts"][name]),
                "drag_impulse_share": impulse(drag["t"], drag["parts"][name]) / total_impulse,
                f"gain_minus_{percent}_m": gain,
                f"change_plus_{percent}_m": loss,
                # 0 for a straight line: the gain equals the loss.
                "nonlinearity_percent": 100 * (gain + loss) / gain if gain else 0.0,
            }
        )
    return sorted(rows, key=lambda row: row[f"gain_minus_{round(100 * change)}_m"], reverse=True)


def _sample_drag(job: tuple) -> tuple:
    """Fly sample `index` of the study: (apogee, {metric: value per part and total}) or a reason."""
    dispersed, index = job
    nominal_cx = np.array(dispersed["rocket"]["aero"]["params"]["cx"])
    try:
        sample = api.monte_carlo_sample(dispersed, index).model_dump(mode="json")
        result = api.run_simulation("flight", sample)
        if result.metrics["apogee_time"] >= sample["integration"]["duration"] - 1.0:
            raise ValueError("the flight ended before apogee")
        drag = flight_drag(sample, result, nominal_cx)
    except Exception as error:  # like the library's study: a failed sample is reported, not fatal
        return None, f"{type(error).__name__}: {error}"
    forces = [*drag["parts"].values(), drag["drag"]]
    at_max_q = int(np.argmax(drag["dynamic_pressure"]))
    values = {
        "peak_N": [float(force.max()) for force in forces],
        "at_max_q_N": [float(force[at_max_q]) for force in forces],
        "impulse_Ns": [impulse(drag["t"], force) for force in forces],
    }
    return result.metrics["apogee_agl"], values


def monte_carlo_drag(
    scenario: dict,
    airframe_mass: float,
    samples: int,
    workers: int = 2,
    max_step: float = monte_carlo.MC_MAX_STEP,
) -> dict:
    """Per sample and part: peak drag, drag at max q and drag impulse to apogee.

    The samples are those of utils.flight.monte_carlo.run with the same seed, flown again because a
    study keeps no trajectories. Returns "parts" (names, "total" last), "apogee_agl_m" (samples),
    "peak_N", "at_max_q_N", "impulse_Ns" (samples x parts; NaN for a failed sample) and "failed"
    (index, reason). Peaks of different parts may occur at different times, so they need not add
    up to the total's peak.
    """
    geometry, table_mach, table_cx = flown_table(scenario)
    # Every sample scales the nominal table, so all have the same parts as the nominal one.
    brake = [AIR_BRAKE] if scenario.get("airbrake") is not None else []
    names = [*split_table(geometry, table_mach, table_cx)["parts"], *brake, "total"]
    short, _ = monte_carlo.to_apogee(scenario, max_step)
    dispersed = add_uncertainties(short, airframe_mass)
    jobs = [(dispersed, index) for index in range(samples)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(_sample_drag, jobs))
    else:
        outcomes = [_sample_drag(job) for job in jobs]

    study = {
        "parts": names,
        "apogee_agl_m": np.full(samples, np.nan),
        "peak_N": np.full((samples, len(names)), np.nan),
        "at_max_q_N": np.full((samples, len(names)), np.nan),
        "impulse_Ns": np.full((samples, len(names)), np.nan),
        "failed": [],
    }
    for index, (apogee, values) in enumerate(outcomes):
        if apogee is None:
            study["failed"].append((index, values))
            continue
        study["apogee_agl_m"][index] = apogee
        for metric, row in values.items():
            study[metric][index] = row
    return study
