"""The forces on a structure, as functions of a flight state, and the cases made of them. The
structure is in load_structure.py, the mechanics in loads.py.

Ported from rocket_loads_2.m (ascentCase, chuteCase, normalSlopes). A force is a function
(structure, state) -> PointLoads; add one to the tuple given to `ascent_case` and the mechanics
do not change.

Limits: preliminary-design aerodynamics for subsonic flight and angles up to about 15 deg
(Barrowman normal force plus body lift; drag as fixed coefficients of the nose-base area). The
drag coefficients are those of the structure file, not those the flight used. SI units, angles
in degrees.
"""

from dataclasses import dataclass

import numpy as np

from utils.post_processing.load_structure import Structure
from utils.post_processing.loads import (
    FREE,
    PointLoads,
    Solution,
    Support,
    combine,
    point_loads,
    solve_case,
)

# ---- flight state -------------------------------------------------------------------------------


@dataclass(frozen=True)
class FlightState:
    """What the forces depend on at one instant."""

    q: float  # Pa, dynamic pressure
    alpha_deg: float = 0.0  # angle of attack
    mach: float = 0.0
    thrust: float = 0.0  # N
    propellant: float = 0.0  # fraction left, 1 = full
    altitude: float = 0.0  # m above sea level
    air_speed: float = 0.0  # m/s
    brake_opening: float = 0.0  # 0 closed to 1 open
    flap_jam: int = 0  # -1 or +1: one brake flap stuck closed, on that side
    fin_side_force: float = 0.0  # N, extra one-sided pressure on the fins


def script_atmosphere(altitude: float) -> tuple[float, float]:
    """(density kg/m^3, speed of sound m/s) of the ISA troposphere, as the script computes it."""
    temperature = 288.15 - 0.0065 * altitude
    pressure = 101325 * (temperature / 288.15) ** 5.2561
    return pressure / (287.05 * temperature), float(np.sqrt(1.4 * 287.05 * temperature))


def script_state(air_speed: float, altitude: float, **others) -> FlightState:
    """A state from a speed and an altitude, with q and Mach from the standard atmosphere."""
    density, sound = script_atmosphere(altitude)
    return FlightState(
        q=0.5 * density * air_speed**2,
        mach=air_speed / sound,
        air_speed=air_speed,
        altitude=altitude,
        **others,
    )


def motor_weight(structure: Structure, propellant: float) -> float:
    """Weight (N) of the motor with that fraction of its propellant left."""
    motor, g = structure.motor, structure.g
    full = motor["loaded_mass"] * g
    empty = (motor["loaded_mass"] - motor["propellant_mass"]) * g
    return empty + propellant * (full - empty)


def weights(structure: Structure, propellant: float) -> np.ndarray:
    """Weight (N) of every mass element of `structure.mass_x`."""
    n = structure.slices
    motor = np.full(n, motor_weight(structure, propellant) / n)
    return np.concatenate([structure.fixed_weights, motor])


# ---- forces in flight ---------------------------------------------------------------------------


def normal_slopes(structure: Structure) -> tuple[np.ndarray, np.ndarray]:
    """Barrowman normal-force slopes (1/rad) and where they act (m): the nose, each diameter
    change (placed inside the shorter section), then the fins."""
    length, diameter = structure.lengths, structure.diameters
    reference = diameter[0]
    x = [structure.aero["nose_cp_fraction"] * length[0]]
    slope = [2.0]
    for k in range(1, len(length)):
        change = 2 * (diameter[k] ** 2 - diameter[k - 1] ** 2) / reference**2
        if change == 0:
            continue
        if length[k] <= length[k - 1]:
            x.append(structure.x_top[k] + 0.25 * length[k])
        else:
            x.append(structure.x_top[k] - 0.25 * length[k - 1])
        slope.append(change)
    fins = structure.fins
    radius = diameter[structure.names.index(fins["section"])] / 2
    mid_chord = np.hypot(
        fins["span"], fins["sweep"] + fins["tip_chord"] / 2 - fins["root_chord"] / 2
    )
    x.append(structure.fin_x)
    slope.append(
        (1 + radius / (fins["span"] + radius))
        * 4
        * fins["count"]
        * (fins["span"] / reference) ** 2
        / (1 + np.sqrt(1 + (2 * mid_chord / (fins["root_chord"] + fins["tip_chord"])) ** 2))
    )
    return np.array(x), np.array(slope)


def drag(structure: Structure, state: FlightState) -> PointLoads:
    """Drag of the nose, the fins and the tubes (spread by wetted area)."""
    force = state.q * structure.reference_area
    aero, n = structure.aero, structure.slices
    wetted = structure.diameters * structure.lengths
    tubes = []
    for k in range(len(wetted)):
        edges = np.linspace(structure.x_top[k], structure.x_bottom[k], n + 1)
        share = force * aero["cd_body"] * wetted[k] / wetted.sum()
        tubes.append(point_loads((edges[:-1] + edges[1:]) / 2, fx=share / n))
    return combine(
        point_loads(structure.nose_drag_x, fx=force * aero["cd_nose"]),
        point_loads(structure.fin_x, fx=force * aero["cd_fins"]),
        *tubes,
    )


def body_lift(structure: Structure, state: FlightState) -> PointLoads:
    """Cross-flow lift of the tubes, K q D L sin(a)|sin(a)| per section."""
    sine = np.sin(np.radians(state.alpha_deg))
    n = structure.slices
    loads = []
    for k in range(len(structure.lengths)):
        edges = np.linspace(structure.x_top[k], structure.x_bottom[k], n + 1)
        area = structure.diameters[k] * structure.lengths[k]
        total = state.q * structure.aero["body_lift"] * area * sine * abs(sine)
        loads.append(point_loads((edges[:-1] + edges[1:]) / 2, fy=total / n))
    return combine(*loads)


def normal_force(structure: Structure, state: FlightState) -> PointLoads:
    """Barrowman normal forces, plus the extra side force on the fins."""
    x, slope = normal_slopes(structure)
    force = state.q * structure.reference_area * slope * np.radians(state.alpha_deg)
    force[-1] += state.fin_side_force
    return point_loads(x, fy=force)


def thrust_or_base_drag(structure: Structure, state: FlightState) -> PointLoads:
    """Thrust while the motor burns; base drag only with the motor off."""
    if state.thrust > 0:
        return point_loads(structure.thrust_x, fx=-state.thrust)
    base = state.q * structure.reference_area * structure.aero["cd_base"]
    return point_loads(structure.length - 1e-6, fx=base)


def airbrake(structure: Structure, state: FlightState) -> PointLoads:
    """Flap drag, and the couple of one stuck flap as a pair of forces inside its section."""
    brake = structure.brake
    force = state.q * brake["cd"] * brake["area"] * state.brake_opening
    loads = point_loads(structure.brake_x, fx=force)
    moment = state.flap_jam * force / brake["flaps"] * brake["cp_radius"]
    if moment == 0:
        return loads
    room = structure.lengths[brake["section_index"]] - brake["x"]
    spread = 1.6 * min(brake["x"], room)
    pair = structure.brake_x + np.array([-spread / 2, spread / 2])
    return combine(loads, point_loads(pair, fy=np.array([moment, -moment]) / spread))


ASCENT_FORCES = (drag, body_lift, normal_force, thrust_or_base_drag, airbrake)


def ascent_case(structure: Structure, state: FlightState, forces=ASCENT_FORCES) -> Solution:
    """Nose-first free flight, powered or coasting. Gravity does not change the internal loads."""
    external = combine(*(force(structure, state) for force in forces))
    return solve_case(
        structure.mass_x,
        weights(structure, state.propellant),
        structure.g,
        (1, 0),
        external,
        FREE,
    )


# ---- recovery and ground ------------------------------------------------------------------------


def chute_case(
    structure: Structure,
    state: FlightState,
    canopy: int,
    theta_deg: float = 0.0,
    steady: bool = False,
) -> tuple[Solution, dict]:
    """Parachute `canopy` (0 = first) opening at `state`, or the steady descent under it. The
    first section has separated; the cord pulls on the anchor at theta_deg to the axis.

    The opening force is Cx q Cd A at the speed before opening (infinite-mass formula): the
    rocket does not slow down while the canopy fills, so it errs high."""
    chute = structure.parachutes[canopy]
    w = weights(structure, state.propellant)
    w[structure.mass_x < structure.x_bottom[0]] = 0  # the first section is gone
    density = script_atmosphere(state.altitude)[0]
    area = np.pi / 4 * chute["diameter"] ** 2
    if steady:
        force, theta, brake_drag = w.sum(), 0.0, 0.0  # the cord carries the airframe weight
    else:
        force = chute["opening_factor"] * state.q * chute["cd"] * area
        theta = np.radians(theta_deg)
        brake = structure.brake
        brake_drag = state.q * brake["cd"] * brake["area"] * state.brake_opening
    external = combine(
        point_loads(structure.anchor_x, fx=-force * np.cos(theta), fy=force * np.sin(theta)),
        point_loads(structure.brake_x, fx=-brake_drag * np.cos(theta) * abs(np.cos(theta))),
    )
    solution = solve_case(structure.mass_x, w, structure.g, (1, 0), external, FREE)
    info = {
        "cord_force_n": float(force),
        "load_factor_g": float(force / w.sum()),
        "descent_rate_m_s": float(np.sqrt(2 * w.sum() / (density * chute["cd"] * area))),
    }
    return solution, info


def standing_case(structure: Structure) -> Solution:
    """Upright on the ground, motor full."""
    return solve_case(
        structure.mass_x,
        weights(structure, 1.0),
        structure.g,
        (1, 0),
        point_loads([]),
        Support("axial", (structure.rest_x,)),
    )


def carried_case(structure: Structure) -> Solution:
    """Lying on two supports, motor full."""
    return solve_case(
        structure.mass_x,
        weights(structure, 1.0),
        structure.g,
        (0, -1),
        point_loads([]),
        Support("two", structure.carry_x),
    )
