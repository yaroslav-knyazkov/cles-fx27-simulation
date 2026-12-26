"""CG, inertia and pitch damping of a rocket, for the 2D (planar) model.

The parts are the shells and fins of the rocket's geometry plus the items of
config/mass_layout.toml. Stations are in m aft of the nose tip, inertias about the CG (kg m^2).

The library has no motor case, so the "dry" rocket here is the airframe plus the empty case. The
propellant is a full cylinder as long as the case (its core diameter is not in the motor data).
"""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients

LAYOUT_FILE = Path(__file__).resolve().parent.parent / "config" / "mass_layout.toml"
SLICES = 200  # per nose or transition shell
DAMPING_MACH = 0.3  # the damping coefficient is one number for the whole flight


@dataclass(frozen=True)
class Part:
    name: str
    mass: float
    station: float  # of its CG
    pitch: float  # inertia about its own CG, across the rocket axis
    roll: float  # about the rocket axis


@dataclass(frozen=True)
class MassSummary:
    mass: float
    cg: float
    pitch: float
    roll: float


def combine(parts: list[Part]) -> MassSummary:
    mass = sum(p.mass for p in parts)
    cg = sum(p.mass * p.station for p in parts) / mass
    pitch = sum(p.pitch + p.mass * (p.station - cg) ** 2 for p in parts)
    return MassSummary(mass, cg, pitch, sum(p.roll for p in parts))


def cylinder(name, mass, start, length, outer, inner=0.0) -> Part:
    squares = outer**2 + inner**2
    pitch = mass * (3.0 * squares + length**2) / 12.0
    return Part(name, mass, start + length / 2, pitch, mass * squares / 2)


def shell(name, start, length, radius_at, wall) -> Part:
    """A thin wall of revolution; radius_at(x) is the outer radius, x from its front end."""
    dx = length / SLICES
    x = (np.arange(SLICES) + 0.5) * dx
    outer = np.array([radius_at(value) for value in x])
    inner = np.maximum(outer - wall["thickness"], 0.0)
    mass = wall["density"] * math.pi * (outer**2 - inner**2) * dx
    total = float(mass.sum())
    cg = float((mass * x).sum() / total)
    squares = outer**2 + inner**2
    pitch = float((mass * (squares / 4 + dx**2 / 12 + (x - cg) ** 2)).sum())
    return Part(name, total, start + cg, pitch, float((mass * squares / 2).sum()))


def nose_radius(nose: dict):
    """Haack-series outer radius (shape_parameter 0: von Karman)."""
    if nose["shape"] != "haack":
        raise NotImplementedError(f"mass of a '{nose['shape']}' nose")
    length, base, c = nose["length"], nose["base_diameter"] / 2, nose["shape_parameter"]

    def radius(x):
        theta = math.acos(1.0 - 2.0 * x / length)
        inside = theta - math.sin(2 * theta) / 2 + c * math.sin(theta) ** 3
        return base * math.sqrt(inside / math.pi)

    return radius


def fin_part(fins: dict, body_radius: float, density: float) -> Part:
    root, tip, span = fins["root_chord"], fins["tip_chord"], fins["semispan"]
    area = (root + tip) / 2 * span
    mass = fins["count"] * area * fins["thickness"] * density
    out = body_radius + span * (root + 2 * tip) / (3 * (root + tip))  # of the fin's centroid
    # chordwise centroid of a trapezoid, from the root leading edge
    y = np.linspace(0.0, 1.0, 101)
    chord = root + (tip - root) * y
    x = np.trapezoid(chord * (fins["sweep_length"] * y + chord / 2), y) / np.trapezoid(chord, y)
    roll = mass * (out**2 + span**2 / 12)
    pitch = roll / 2 + mass * ((root + tip) / 2) ** 2 / 12  # three or more even fins
    return Part("fins", mass, fins["station"] + float(x), pitch, roll)


def airframe_parts(geometry: dict, layout_name: str, case_length: float) -> list[Part]:
    """Every part of the airframe (no motor), before scaling to the dry mass."""
    with LAYOUT_FILE.open("rb") as file:
        layout = tomllib.load(file)
    if not isinstance(layout.get(layout_name), list) or layout_name == "common":
        known = [k for k, v in layout.items() if isinstance(v, list) and k != "common"]
        raise KeyError(f"no mass layout '{layout_name}' in {LAYOUT_FILE.name}; it has {known}")
    walls = layout["shell"]

    nose = geometry["nose"]
    parts = [shell("nose", 0.0, nose["length"], nose_radius(nose), walls["nose"])]
    x = nose["length"]
    for name in ["forward_tube", "mid_transition", "aft_tube", "tail_transition"]:
        if name not in geometry:
            continue
        section = geometry[name]
        if name == "tail_transition":
            body_end = x
        wall = walls["tube"] if "diameter" in section else walls[name]
        fore = section.get("diameter", section.get("fore_diameter")) / 2
        aft = section.get("diameter", section.get("aft_diameter")) / 2
        length = section["length"]
        parts.append(
            shell(name, x, length, lambda s, a=fore, b=aft, n=length: a + (b - a) * s / n, wall)
        )
        if name in ("forward_tube", "aft_tube"):
            fin_radius = fore  # the fins sit on the last tube
        x += length
    parts.append(fin_part(geometry["fins"], fin_radius, walls["fins"]["density"]))

    origin = {
        "nose_base": nose["length"],
        "body_end": body_end,
        "motor_front": body_end + layout["motor_overhang"] - case_length,
    }
    for item in layout["common"] + layout[layout_name]:
        outer, inner = item["outer_radius"], item.get("inner_radius", 0.0)
        mass = item.get("mass")
        if mass is None:
            mass = item["density"] * math.pi * (outer**2 - inner**2) * item["length"]
        start = origin[item["from"]] + item["start"]
        parts.append(cylinder(item["name"], mass, start, item["length"], outer, inner))
    return parts


def motor_station(geometry: dict, case_length: float) -> tuple[float, float]:
    """(middle of the motor, nozzle end)."""
    with LAYOUT_FILE.open("rb") as file:
        overhang = tomllib.load(file)["motor_overhang"]
    sections = ["nose", "forward_tube", "mid_transition", "aft_tube"]
    end = sum(geometry[name]["length"] for name in sections if name in geometry) + overhang
    return end - case_length / 2, end


def pitch_damping(geometry: dict, cg: float) -> float:
    """C_mq of the library, M = q S d (d / 2V) C_mq omega: every component meets the air at the
    extra angle omega (x_i - cg) / V, so C_mq = -2 sum C_Na,i (x_i - cg)^2 / d^2."""
    vehicle = VehicleGeometry.model_validate(geometry)
    components = normal_force_coefficients(vehicle, np.array([DAMPING_MACH])).components
    total = sum(float(c.slope[0]) * (float(c.station[0]) - cg) ** 2 for c in components)
    return -2.0 * total / vehicle.reference_diameter**2


def rigid_body_fields(rocket: dict, motor: dict) -> tuple[dict, dict]:
    """(rocket fields, motor fields) of the scenario that only a rotating rocket needs."""
    geometry, case = rocket["geometry"], motor["case_length"]
    airframe = combine(airframe_parts(geometry, rocket["mass_layout"], case))
    factor = rocket["dry_mass"] / airframe.mass
    middle, nozzle = motor_station(geometry, case)
    radius = motor["diameter"] / 2
    wall = Part(  # the empty case: a thin tube
        "motor case",
        motor["case_mass"],
        middle,
        motor["case_mass"] * (radius**2 / 2 + case**2 / 12),
        motor["case_mass"] * radius**2,
    )
    body = Part(
        "airframe", rocket["dry_mass"], airframe.cg, factor * airframe.pitch, factor * airframe.roll
    )
    dry = combine([body, wall])
    propellant = cylinder("propellant", motor["propellant_mass"], 0.0, case, radius)
    return (
        {
            "cg_dry": dry.cg,
            "inertia_dry": {"roll": dry.roll, "pitch": dry.pitch, "yaw": dry.pitch},
            "rigid_body": {"c_mq": pitch_damping(geometry, dry.cg)},
        },
        {
            "propellant_station": middle,
            "propellant_inertia": {"roll": propellant.roll, "pitch": propellant.pitch},
            "nozzle_station": nozzle,
        },
    )
