"""Mass, CG, inertia and pitch damping of a rocket, for the 2D (planar) model and the fin sizing.

The parts are the shells and fins of the rocket's geometry plus the items of
config/mass_layout.toml. Stations are in m aft of the nose tip, inertias about the CG (kg m^2).

The dry_mass of the rocket file is kept: every part but the fins is scaled to it. The fins are
flat plates (no fillets, tabs or glue), so that another fin changes mass, CG and inertia.

The library has no motor case, so the "dry" rocket here is the airframe plus the empty case. The
propellant is a full cylinder as long as the case (its core diameter is not in the motor data).
"""

import math
import tomllib
from dataclasses import dataclass, replace

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients

from utils.paths import CONFIG

LAYOUT_FILE = CONFIG / "mass_layout.toml"
SLICES = 200  # per nose or transition shell
DAMPING_MACH = 0.3  # the damping coefficient is one number for the whole flight


# -- parts ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    name: str
    mass: float
    cg: float  # station
    pitch: float  # inertia about its own CG, across the rocket axis
    roll: float  # about the rocket axis


def combine(parts: list[Part], name: str = "total") -> Part:
    mass = sum(p.mass for p in parts)
    cg = sum(p.mass * p.cg for p in parts) / mass
    pitch = sum(p.pitch + p.mass * (p.cg - cg) ** 2 for p in parts)
    return Part(name, mass, cg, pitch, sum(p.roll for p in parts))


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


def fin_part(geometry: dict, density: float) -> Part:
    """All fins (3 or more, equally spaced): trapezoidal plates of constant thickness."""
    shape = VehicleGeometry.model_validate(geometry)
    fins = shape.fins
    if fins.count < 3:
        raise ValueError("the pitch inertia of the fins needs 3 or more fins")
    # Gauss points along the span: exact here, the integrands are cubic in y.
    node, weight = np.polynomial.legendre.leggauss(3)
    share = (node + 1) / 2
    weight = weight * fins.semispan / 2
    chord = fins.root_chord + (fins.tip_chord - fins.root_chord) * share
    leading = fins.sweep_length * share  # from the root leading edge
    out = shape.fin_root_radius + fins.semispan * share
    area = np.sum(weight * chord)
    x = np.sum(weight * chord * (leading + chord / 2)) / area
    along = np.sum(weight * (leading**2 * chord + leading * chord**2 + chord**3 / 3)) - area * x**2
    radial = np.sum(weight * chord * out**2)
    plates = fins.count * density * fins.thickness  # kg per m^2 of one fin
    return Part(
        "fins",
        float(plates * area),
        float(fins.station + x),
        # sin^2 of the fin angles adds up to N/2 over N >= 3 fins: half of the radial part.
        float(plates * (along + radial / 2)),
        float(plates * radial),
    )


# -- the airframe --------------------------------------------------------------------------------


def read_layout() -> dict:
    with LAYOUT_FILE.open("rb") as file:
        return tomllib.load(file)


def body_end(geometry: dict) -> float:
    """Station of the end of the motor tube, where the fins end too."""
    sections = ["nose", "forward_tube", "mid_transition", "aft_tube"]
    return sum(geometry[name]["length"] for name in sections if name in geometry)


def fixed_parts(geometry: dict, layout_name: str, case_length: float) -> list[Part]:
    """Every part of the airframe but the fins, before scaling to the dry mass."""
    layout = read_layout()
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
        wall = walls["tube"] if "diameter" in section else walls[name]
        fore = section.get("diameter", section.get("fore_diameter")) / 2
        aft = section.get("diameter", section.get("aft_diameter")) / 2
        length = section["length"]
        parts.append(
            shell(name, x, length, lambda s, a=fore, b=aft, n=length: a + (b - a) * s / n, wall)
        )
        x += length

    end = body_end(geometry)
    origin = {
        "nose_base": nose["length"],
        "body_end": end,
        "motor_front": end + layout["motor_overhang"] - case_length,
    }
    for item in layout["common"] + layout[layout_name]:
        outer, inner = item["outer_radius"], item.get("inner_radius", 0.0)
        mass = item.get("mass")
        if mass is None:
            mass = item["density"] * math.pi * (outer**2 - inner**2) * item["length"]
        start = origin[item["from"]] + item["start"]
        parts.append(cylinder(item["name"], mass, start, item["length"], outer, inner))
    return parts


# -- the whole rocket ----------------------------------------------------------------------------


@dataclass(frozen=True)
class MassModel:
    """A rocket with its motor. The fins may change; everything else stays as it is."""

    rest: Part  # the airframe without its fins
    fin_density: float  # kg/m^3
    case: Part  # the empty motor
    propellant: Part  # at ignition
    nozzle: float  # station of the nozzle end
    scale: float  # applied to the masses of `rest`

    def airframe(self, geometry: dict) -> Part:
        """Without the motor: what dry_mass of a rocket file means."""
        return combine([self.rest, fin_part(geometry, self.fin_density)])

    def dry(self, geometry: dict) -> Part:
        """With the empty motor: the library's dry rocket."""
        return combine([self.airframe(geometry), self.case])

    def wet(self, geometry: dict) -> Part:
        """At lift-off."""
        return combine([self.dry(geometry), self.propellant])

    def fields(self, geometry: dict) -> tuple[dict, dict]:
        """(rocket fields, motor fields) of the scenario that only a rotating rocket needs."""
        dry = self.dry(geometry)
        return (
            {
                "cg_dry": dry.cg,
                "inertia_dry": {"roll": dry.roll, "pitch": dry.pitch, "yaw": dry.pitch},
                "rigid_body": {"c_mq": pitch_damping(geometry, dry.cg)},
            },
            {
                "propellant_station": self.propellant.cg,
                "propellant_inertia": {
                    "roll": self.propellant.roll,
                    "pitch": self.propellant.pitch,
                },
                "nozzle_station": self.nozzle,
            },
        )


def mass_model(rocket: dict, motor: dict) -> MassModel:
    """From the tables of config/rockets/<name>.toml and config/motors/<name>.toml."""
    layout = read_layout()
    geometry, length = rocket["geometry"], motor["case_length"]
    density = layout["shell"]["fins"]["density"]
    rest = combine(fixed_parts(geometry, rocket["mass_layout"], length), "airframe without fins")
    scale = (rocket["dry_mass"] - fin_part(geometry, density).mass) / rest.mass
    rest = replace(
        rest, mass=scale * rest.mass, pitch=scale * rest.pitch, roll=scale * rest.roll
    )

    nozzle = body_end(geometry) + layout["motor_overhang"]
    radius, mass = motor["diameter"] / 2, motor["case_mass"]
    case = Part(  # a thin tube
        "motor case",
        mass,
        nozzle - length / 2,
        mass * (radius**2 / 2 + length**2 / 12),
        mass * radius**2,
    )
    propellant = cylinder("propellant", motor["propellant_mass"], nozzle - length, length, radius)
    return MassModel(rest, density, case, propellant, nozzle, scale)


def pitch_damping(geometry: dict, cg: float) -> float:
    """C_mq of the library, M = q S d (d / 2V) C_mq omega: every component meets the air at the
    extra angle omega (x_i - cg) / V, so C_mq = -2 sum C_Na,i (x_i - cg)^2 / d^2."""
    vehicle = VehicleGeometry.model_validate(geometry)
    components = normal_force_coefficients(vehicle, np.array([DAMPING_MACH])).components
    total = sum(float(c.slope[0]) * (float(c.station[0]) - cg) ** 2 for c in components)
    return -2.0 * total / vehicle.reference_diameter**2
