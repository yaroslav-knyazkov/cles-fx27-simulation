"""Loads over many flight states: the simulated flight, the script's hand-typed envelope, and the
worst case per joint.

The point-mass flight has NO angle of attack. `flight_states` ASSUMES alpha = atan(gust / air
speed), capped at 15 deg (the range of the aerodynamic model) and zero on the rail: the rail takes
the side load, which is NOT modelled, so rail samples count for the axial force only (V = M = 0).
SI units, angles in degrees.
"""

from dataclasses import dataclass

import numpy as np

from utils.post_processing.load_forces import (
    FlightState,
    ascent_case,
    chute_case,
    motor_weight,
    script_state,
)
from utils.post_processing.load_structure import Structure
from utils.post_processing.loads import Solution, internal_loads, screw_loads, section_stress

ALPHA_LIMIT_DEG = 15.0  # the small-angle range of the Barrowman forces
CORD_ANGLES_DEG = tuple(range(0, 181, 15))


@dataclass(frozen=True)
class Case:
    """One case to solve. `canopy` None is flight under ascent forces, else that parachute
    opening with the cord at theta_deg."""

    state: FlightState
    label: str = ""
    canopy: int | None = None
    theta_deg: float = 0.0
    speed_source: str = ""  # parachute cases of a flight: where the opening speed comes from

    def solve(self, structure: Structure) -> Solution:
        if self.canopy is None:
            return ascent_case(structure, self.state)
        return chute_case(structure, self.state, self.canopy, self.theta_deg)[0]


# ---- states of a simulated flight ---------------------------------------------------------------


def gust_alpha(air_speed: np.ndarray, gust: float, on_rail: np.ndarray):
    """(alpha used, uncapped alpha) in degrees for a sideways gust (m/s). The used angle stays
    within the cap whatever the sign."""
    raw = np.degrees(np.arctan2(gust, air_speed))
    used = np.where(on_rail, 0.0, np.clip(raw, -ALPHA_LIMIT_DEG, ALPHA_LIMIT_DEG))
    return used, raw


def check_gust(gust: float) -> None:
    if not (np.isfinite(gust) and gust >= 0):
        raise ValueError(f"gust must be a finite speed of 0 m/s or more, not {gust}")


@dataclass(frozen=True)
class Flight:
    """The states of a flight from launch to apogee, one per stored sample."""

    t: np.ndarray
    height: np.ndarray
    states: list[FlightState]
    alpha_uncapped_deg: np.ndarray
    capped: np.ndarray
    on_rail: np.ndarray
    flown_mass: np.ndarray  # kg
    flown_drag: np.ndarray  # N, body plus air brake


def event_time(result, kind: str, default: float) -> float:
    return next((e.time for e in result.events.events if e.kind == kind), default)


def flight_states(result, history, gust: float) -> Flight:
    """States from `api.run_simulation` and `api.flight_history`, up to the apogee.

    The propellant left follows the flown mass."""
    check_gust(gust)
    t = history.t
    keep = t <= event_time(result, "apogee", t[-1])
    t = t[keep]
    on_rail = t < event_time(result, "rail_exit", t[0])
    air_speed = history.air_speed[keep]
    alpha, raw = gust_alpha(air_speed, gust, on_rail)
    mass = history.mass
    burnt_out, full = mass.min(), mass[0]
    propellant = np.clip((mass[keep] - burnt_out) / (full - burnt_out), 0, 1)
    opening = result.trajectory.aux.get("airbrake_extension")
    opening = np.zeros(t.size) if opening is None else opening[0][keep]
    q = history.dynamic_pressure[keep]
    mach = history.mach[keep]
    thrust = history.thrust[keep]
    altitude = history.altitude[keep]
    states = [
        FlightState(
            q=float(q[i]),
            alpha_deg=float(alpha[i]),
            mach=float(mach[i]),
            thrust=float(thrust[i]),
            propellant=float(propellant[i]),
            altitude=float(altitude[i]),
            air_speed=float(air_speed[i]),
            brake_opening=float(opening[i]),
        )
        for i in range(t.size)
    ]
    return Flight(
        t=t,
        height=history.height[keep],
        states=states,
        alpha_uncapped_deg=raw,
        capped=(raw > ALPHA_LIMIT_DEG) & ~on_rail,
        on_rail=on_rail,
        flown_mass=mass[keep],
        flown_drag=(history.drag + history.actuator_force)[keep],
    )


def structure_mass(structure: Structure, propellant: float) -> float:
    """Total mass (kg) the structure file gives with that fraction of propellant left."""
    return (structure.fixed_weights.sum() + motor_weight(structure, propellant)) / structure.g


def structure_drag(structure: Structure, state: FlightState) -> float:
    """Drag (N) the structure file's coefficients give at that state."""
    aero, brake = structure.aero, structure.brake
    cd = aero["cd_nose"] + aero["cd_body"] + aero["cd_fins"]
    cd += aero["cd_base"] if state.thrust <= 0 else 0
    flaps = brake["cd"] * brake["area"] * state.brake_opening
    return state.q * (structure.reference_area * cd + flaps)


def mismatches(structure: Structure, flight: Flight, flown_motor: dict | None = None) -> list:
    """Where the structure file differs from what was flown: total mass, drag, motor. Nothing is
    rescaled. `flown_motor` is the table of the flight's motor file."""
    rows = []

    def add(quantity: str, when: str, own: float, flown: float, time: float = np.nan) -> None:
        rows.append(
            {
                "quantity": quantity,
                "when": when,
                "time_s": time,
                "structure": float(own),
                "flight": float(flown),
                "difference_pct": float(100 * (own - flown) / flown) if flown else np.nan,
            }
        )

    for when, i in (("lift-off", 0), ("burnout", -1)):  # propellant gone by the apogee
        own = structure_mass(structure, flight.states[i].propellant)
        add("total mass (kg)", when, own, flight.flown_mass[i])

    own = np.array([structure_drag(structure, s) for s in flight.states])
    flown = flight.flown_drag
    i = int(np.argmax([s.q for s in flight.states]))
    add("drag (N)", "max q", own[i], flown[i], flight.t[i])
    # coasting: motor off after it has burnt, with drag worth comparing
    off = np.array([s.thrust <= 0 and s.propellant < 0.5 for s in flight.states])
    coasting = np.flatnonzero(off & (flown > 1.0))
    if coasting.size:
        first = coasting[0]
        add("drag (N)", "burnout", own[first], flown[first], flight.t[first])
        worst = coasting[np.argmax(np.abs(own[coasting] / flown[coasting] - 1))]
        add("drag (N)", "largest while coasting", own[worst], flown[worst], flight.t[worst])

    if flown_motor is not None:
        motor = structure.motor
        loaded = flown_motor["case_mass"] + flown_motor["propellant_mass"]
        add("motor loaded mass (kg)", "", motor["loaded_mass"], loaded)
        add("motor propellant mass (kg)", "", motor["propellant_mass"],
            flown_motor["propellant_mass"])
        add("motor length (m)", "", motor["length"], flown_motor["case_length"])
        add("motor diameter (m)", "", motor["diameter"], flown_motor["diameter"])
    return rows


def flight_cases(flight: Flight) -> list["Case"]:
    """One case per sample of the flight, the rail samples labelled.

    On the rail only the axial force N is real: the rail holds the rocket sideways and those
    forces are NOT modelled, so alpha is 0 there, V and M come out 0, and screw loads and
    stresses follow from N alone."""
    return [
        Case(state, "flight, ON THE RAIL" if rail else "flight")
        for state, rail in zip(flight.states, flight.on_rail, strict=True)
    ]


# ---- the script's hand-typed comparison case ----------------------------------------------------


def normal_envelope(
    structure, top_speed, design_alpha, peak_thrust, altitude, fin_side_force=0.0
) -> list[Case]:
    """Top speed, -/0/+ design angle, motor off or at peak thrust, all at once."""
    cases = []
    for alpha in (-design_alpha, 0.0, design_alpha):
        for boost in (0, 1):
            state = script_state(
                top_speed,
                altitude,
                alpha_deg=alpha,
                thrust=boost * peak_thrust,
                propellant=boost,
                fin_side_force=abs(fin_side_force) * (1 if alpha >= 0 else -1),
            )
            motor = "peak thrust" if boost else "motor off"
            cases.append(Case(state, f"{top_speed:.0f} m/s, {alpha:+.0f} deg, {motor}"))
    return cases


def brake_envelope(
    structure, top_speed, design_alpha, peak_thrust, altitude, fin_side_force=0.0
) -> list[Case]:
    """As `normal_envelope` with the brakes open: all flaps, or one stuck."""
    cases = []
    for alpha in (-design_alpha, 0.0, design_alpha):
        for boost in (0, 1):
            for jam in (-1, 0, 1):
                state = script_state(
                    top_speed,
                    altitude,
                    alpha_deg=alpha,
                    thrust=boost * peak_thrust,
                    propellant=boost,
                    brake_opening=1.0,
                    flap_jam=jam,
                    fin_side_force=abs(fin_side_force) * (1 if alpha >= 0 else -1),
                )
                motor = "peak thrust" if boost else "motor off"
                flaps = "all flaps open" if jam == 0 else f"one flap stuck (side {jam:+d})"
                label = f"{top_speed:.0f} m/s, {alpha:+.0f} deg, {motor}, {flaps}"
                cases.append(Case(state, label))
    return cases


def chute_envelope(structure, speeds, altitude) -> list[Case]:
    """Every parachute at its speed, the cord at any angle, brakes open or closed, motor full
    (early ejection) or burnt out."""
    cases = []
    for canopy, speed in enumerate(speeds):
        name = structure.parachutes[canopy]["name"]
        for theta in CORD_ANGLES_DEG:
            for opening in (0.0, 1.0):
                for propellant in (0.0, 1.0):
                    state = script_state(
                        speed, altitude, brake_opening=opening, propellant=propellant
                    )
                    brakes = "open" if opening else "closed"
                    label = (
                        f"{name} at {speed:.0f} m/s, cord {theta} deg, airbrakes {brakes}, "
                        f"propellant {100 * propellant:.0f}%"
                    )
                    cases.append(Case(state, label, canopy, float(theta)))
    return cases


def parachute_cases(structure, result, history) -> list[Case]:
    """Openings of the parachutes, the cord at any angle, brakes closed, motor burnt out. q and
    Mach come from the flight's own atmosphere.

    A `parachute_open` event of the flight gives canopy k the speed at that time. Without one, the
    first canopy opens BOTH at the simulated apogee speed and at the speed typed in the structure
    file (the larger load governs), and any other canopy at its typed speed. A typed speed is
    taken in the air at the launch site, the densest."""
    events = {e.canopy: e.time for e in result.events.events if e.kind == "parachute_open"}
    apogee = event_time(result, "apogee", history.t[-1])
    moving = np.flatnonzero(history.air_speed > 1.0)
    site = moving[np.argmin(history.altitude[moving])]
    # per unit speed, at the site: q / v^2 and M / v
    q_per_v2 = history.dynamic_pressure[site] / history.air_speed[site] ** 2
    mach_per_v = history.mach[site] / history.air_speed[site]

    def at(time: float) -> FlightState:
        q, mach, altitude, speed = (
            float(np.interp(time, history.t, values))
            for values in (
                history.dynamic_pressure,
                history.mach,
                history.altitude,
                history.air_speed,
            )
        )
        return FlightState(q=q, mach=mach, altitude=altitude, air_speed=speed)

    def typed(speed: float) -> FlightState:
        return FlightState(
            q=float(q_per_v2 * speed**2),
            mach=float(mach_per_v * speed),
            altitude=float(history.altitude[site]),
            air_speed=speed,
        )

    cases = []
    for canopy, chute in enumerate(structure.parachutes):
        if canopy + 1 in events:
            openings = [("simulated opening", at(events[canopy + 1]))]
        else:
            openings = [("typed speed", typed(chute["worst_speed"]))]
            if canopy == 0:
                openings.insert(0, ("simulated apogee", at(apogee)))
        for source, state in openings:
            for theta in CORD_ANGLES_DEG:
                label = (
                    f"{chute['name']} at {state.air_speed:.1f} m/s ({source}), cord {theta} deg"
                )
                cases.append(Case(state, label, canopy, float(theta), source))
    return cases


def parachute_table(structure: Structure, cases: list[Case], swept: "Swept") -> list[dict]:
    """One row per canopy and opening speed: the force and the largest |N|, |V|, |M| at every
    joint over the cord angles. `governs` marks the fastest speed of each canopy."""
    groups: dict = {}
    for i, case in enumerate(cases):
        groups.setdefault((case.canopy, case.speed_source), []).append(i)
    fastest = {
        canopy: max(c.state.q for c in cases if c.canopy == canopy) for canopy, _ in groups
    }
    rows = []
    for (canopy, source), index in groups.items():
        state = cases[index[0]].state
        row = {
            "parachute": structure.parachutes[canopy]["name"],
            "speed_source": source,
            "speed_m_s": state.air_speed,
            "q_pa": state.q,
            "cord_force_n": chute_case(structure, state, canopy)[1]["cord_force_n"],
            "governs": state.q == fastest[canopy],
        }
        for j, joint in enumerate(structure.joints):
            for letter, values in (("N_n", swept.n), ("V_n", swept.v), ("M_nm", swept.m)):
                row[f"{joint.tag}_{letter}"] = float(np.abs(values[index, j]).max())
        rows.append(row)
    return rows


# ---- sweep and worst case -----------------------------------------------------------------------


def joint_screw_loads(structure: Structure, n, v, m):
    """(axial, across, resultant) screw loads; the last axis of n, v, m runs over the joints."""
    count = np.array([joint.screws for joint in structure.joints])
    radius = np.array([joint.radius for joint in structure.joints])
    return screw_loads(n, v, m, count, radius)


@dataclass(frozen=True)
class Swept:
    """One row per case, one column per joint (N, V, M, screw) or per grid point (grid_*)."""

    n: np.ndarray
    v: np.ndarray
    m: np.ndarray
    screw: np.ndarray
    grid: np.ndarray
    grid_n: np.ndarray
    grid_v: np.ndarray
    grid_m: np.ndarray


def join(*swept: Swept) -> Swept:
    """The rows of several sweeps of one structure, one after another."""
    names = ("n", "v", "m", "screw", "grid_n", "grid_v", "grid_m")
    rows = {name: np.concatenate([getattr(s, name) for s in swept]) for name in names}
    return Swept(grid=swept[0].grid, **rows)


def intervals(t: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """(first, last) time of every unbroken stretch where the mask holds."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return [(float(t[a]), float(t[b])) for a, b in zip(starts, ends, strict=True)]


def sweep(structure: Structure, cases, points: int = 400) -> Swept:
    """Solve every case (a Case or a FlightState) and cut it at the joints and along the axis."""
    grid = np.linspace(0, structure.length, points)
    cuts = np.concatenate([structure.joint_x, grid])
    values = []
    for case in cases:
        case = case if isinstance(case, Case) else Case(case)
        values.append(internal_loads(case.solve(structure), cuts))
    n, v, m = np.array(values).transpose(1, 0, 2)
    j = len(structure.joints)
    screw = joint_screw_loads(structure, n[:, :j], v[:, :j], m[:, :j])[2]
    return Swept(n[:, :j], v[:, :j], m[:, :j], screw, grid, n[:, j:], v[:, j:], m[:, j:])


def worst_rows(structure: Structure, source: str, cases, times, swept: Swept) -> list[dict]:
    """The worst case of every joint and load type, one row each. `times` are seconds, or None.

    "governing" is the case with the lowest margin, allowable / load - 1, at joints that have an
    allowable: the load is that on one screw, or the tension on a latch."""
    cases = [case if isinstance(case, Case) else Case(case) for case in cases]
    rows = []
    for j, joint in enumerate(structure.joints):
        screw = swept.screw[:, j]
        picks = [
            ("tension", np.maximum(swept.n[:, j], 0), "N"),
            ("compression", np.maximum(-swept.n[:, j], 0), "N"),
            ("shear", np.abs(swept.v[:, j]), "N"),
            ("moment", np.abs(swept.m[:, j]), "N m"),
        ]
        if not np.isnan(screw).all():
            picks.append(("screw", screw, "N"))
        # what the allowable is compared with: one screw, or the pull on a latch
        checked = picks[0][1] if joint.screws == 1 else screw
        if not np.isnan(joint.allowable):
            picks.append(("governing", checked, "margin"))
        for load, values, unit in picks:
            i = int(np.argmax(values))
            value = float(values[i])
            used = float(checked[i] / joint.allowable)
            if load == "governing":
                value = float(joint.allowable / checked[i] - 1) if checked[i] > 0 else np.inf
            found = load == "governing" or value > 0.01
            state = cases[i].state
            rows.append(
                {
                    "source": source,
                    "joint": joint.name,
                    "load": load,
                    "value": value,
                    "unit": unit,
                    "utilisation": used if load in ("screw", "governing") else np.nan,
                    "n_n": float(swept.n[i, j]) if found else np.nan,
                    "v_n": float(swept.v[i, j]) if found else np.nan,
                    "m_nm": float(swept.m[i, j]) if found else np.nan,
                    "time_s": times[i] if found and times is not None else np.nan,
                    "mach": state.mach if found else np.nan,
                    "q_pa": state.q if found else np.nan,
                    "alpha_deg": state.alpha_deg if found else np.nan,
                    "thrust_n": state.thrust if found else np.nan,
                    "case": cases[i].label if found else "",
                }
            )
    return rows


def screw_study(structure: Structure, swept: list[Swept], counts=range(3, 13)) -> list[dict]:
    """Largest resultant screw load (N) at every joint over all cases, per number of screws."""
    n, v, m = (np.concatenate([getattr(s, name) for s in swept]) for name in ("n", "v", "m"))
    radius = np.array([joint.radius for joint in structure.joints])
    rows = []
    for count in counts:
        worst = screw_loads(n, v, m, count, radius)[2].max(axis=0)
        tags = [joint.tag for joint in structure.joints]
        rows.append({"screws": count} | dict(zip(tags, worst.tolist(), strict=True)))
    return rows


def peak_stress(structure: Structure, solutions) -> np.ndarray:
    """Largest screening stress (Pa) of each section over the solutions."""
    grid = np.linspace(0, structure.length, 800)
    stress = np.zeros(len(structure.names))
    for solution in solutions:
        n, _, m = internal_loads(solution, grid)
        for k in range(len(structure.names)):
            inside = (grid >= structure.x_top[k]) & (grid <= structure.x_bottom[k])
            value = section_stress(
                n[inside], m[inside], structure.diameters[k], structure.walls[k]
            )
            stress[k] = max(stress[k], value.max())
    return stress
