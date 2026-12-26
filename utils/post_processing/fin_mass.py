"""Mass, centre of mass and pitch inertia of the rocket when the fins change.

The airframe is the fins (from their geometry and density) plus the REST of the rocket, which
does not change. The rest comes from config/mass/<case>.toml: a part list, or only the airframe's
centre of mass and pitch inertia. The rest keeps the case's dry_mass for the present fins.

The motor is added as in the library: its case is part of the library's "dry" rocket, the
propellant is separate. Both are cylinders with their aft end at the rocket's aft end.

Stations x are in m from the nose tip. Limits: parts are points, or rods along the axis if they
have a length (their radius is left out of the pitch inertia); the fins are flat plates without
fillets; fin tabs and glue are not counted.
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.load_case import read_toml

# A part list this far from dry_mass is more likely wrong than incomplete.
MAX_SCALE_ERROR = 0.1


@dataclass(frozen=True)
class Body:
    """A rigid lump: mass (kg), centre of mass x (m), pitch inertia about it (kg m^2)."""

    mass: float
    cg: float
    inertia: float


def combine(*bodies: Body) -> Body:
    mass = sum(b.mass for b in bodies)
    cg = sum(b.mass * b.cg for b in bodies) / mass
    return Body(mass, cg, sum(b.inertia + b.mass * (b.cg - cg) ** 2 for b in bodies))


def subtract(total: Body, part: Body) -> Body:
    """What is left of `total` without `part`."""
    mass = total.mass - part.mass
    cg = (total.mass * total.cg - part.mass * part.cg) / mass
    inertia = (
        total.inertia
        + total.mass * (total.cg - cg) ** 2
        - part.inertia
        - part.mass * (part.cg - cg) ** 2
    )
    return Body(mass, cg, inertia)


def fin_set(geometry: dict, density: float) -> Body:
    """All fins (3 or more, equally spaced): trapezoidal plates of constant thickness."""
    shape = VehicleGeometry.model_validate(geometry)
    fins = shape.fins
    if fins.count < 3:
        raise ValueError("the pitch inertia of the fin set needs 3 or more fins")
    radius = shape.fin_root_radius
    # Gauss points along the span: exact here, the integrands are cubic in y.
    node, weight = np.polynomial.legendre.leggauss(3)
    y = fins.semispan * (node + 1) / 2
    weight = weight * fins.semispan / 2
    share = y / fins.semispan
    chord = fins.root_chord + (fins.tip_chord - fins.root_chord) * share
    leading = fins.sweep_length * share  # from the root leading edge
    area = np.sum(weight * chord)
    x = np.sum(weight * chord * (leading + chord / 2)) / area
    along = np.sum(weight * (leading**2 * chord + leading * chord**2 + chord**3 / 3)) - area * x**2
    radial = np.sum(weight * chord * (radius + y) ** 2)
    per_area = density * fins.thickness
    mass = fins.count * per_area * area
    # Summed over N >= 3 fins, sin^2 of their angles gives N/2: half of the radial part.
    inertia = fins.count * per_area * (along + radial / 2)
    return Body(float(mass), float(fins.station + x), float(inertia))


def _part(entry: dict, length: float) -> Body:
    name = entry.get("name", "?")
    mass, x, own = entry.get("mass"), entry.get("x"), entry.get("length", 0.0)
    if mass is None or x is None or not (math.isfinite(mass) and mass > 0):
        raise ValueError(f"part '{name}': needs a mass > 0 and a position x")
    if not (0.0 <= x <= length) or not (0.0 <= own <= length):
        raise ValueError(f"part '{name}': x and length must lie within the rocket ({length} m)")
    return Body(float(mass), float(x), float(mass * own**2 / 12))


def rest_of_rocket(spec: dict, dry_mass: float, fins: Body, length: float) -> tuple[Body, float]:
    """(the airframe without the present fins, factor the part masses were scaled by)."""
    parts = spec.get("part")
    given = [key for key in ("cg_dry", "inertia_pitch_dry") if key in spec]
    if bool(parts) == bool(given) or len(given) == 1:
        raise ValueError(
            "a mass file needs EITHER a 'part' list OR both cg_dry and inertia_pitch_dry"
        )
    if parts:
        total = combine(*(_part(entry, length) for entry in parts))
        factor = (dry_mass - fins.mass) / total.mass
        if abs(factor - 1) > MAX_SCALE_ERROR:
            raise ValueError(
                f"the parts ({total.mass:.3f} kg) and the fins ({fins.mass:.3f} kg) are more "
                f"than {MAX_SCALE_ERROR:.0%} away from dry_mass {dry_mass:.3f} kg"
            )
        return Body(total.mass * factor, total.cg, total.inertia * factor), factor
    cg, inertia = spec["cg_dry"], spec["inertia_pitch_dry"]
    if not (0.0 < cg < length and inertia > 0):
        raise ValueError("cg_dry must lie within the rocket and inertia_pitch_dry must be > 0")
    rest = subtract(Body(dry_mass, cg, inertia), fins)
    if not (rest.mass > 0 and rest.inertia > 0 and 0.0 < rest.cg < length):
        raise ValueError(
            "cg_dry and inertia_pitch_dry are impossible: the airframe without fins would have "
            f"mass {rest.mass:.3f} kg, cg {rest.cg:.3f} m, inertia {rest.inertia:.3f} kg m^2"
        )
    return rest, 1.0


@dataclass(frozen=True)
class MassModel:
    rest: Body  # airframe without fins and motor
    density: float  # of the fin plate, kg/m^3
    case: Body  # empty motor
    propellant: Body  # at ignition
    motor_diameter: float
    scale: float  # applied to the part masses
    example: bool  # the mass file says it is an example
    rocket: str  # config/rockets/<rocket>.toml; CFD files are checked against it

    def airframe(self, geometry: dict) -> Body:
        """Without motor: what dry_mass of a rocket file means."""
        return combine(self.rest, fin_set(geometry, self.density))

    def dry(self, geometry: dict) -> Body:
        """With the empty motor: the library's dry rocket."""
        return combine(self.airframe(geometry), self.case)

    def wet(self, geometry: dict) -> Body:
        """At lift-off."""
        return combine(self.dry(geometry), self.propellant)

    def apply(self, scenario: dict) -> dict:
        """A copy of the scenario with the masses of its geometry. Every field a rotating rocket
        reads is replaced, whatever utils/case/load_case.py had put there."""
        new = copy.deepcopy(scenario)
        dry = self.dry(scenario["rocket"]["geometry"])
        radius = scenario["rocket"]["reference_diameter"] / 2
        new["rocket"].update(
            dry_mass=dry.mass,
            cg_dry=dry.cg,
            # roll is not used by the planar flight: a thin shell as a rough value
            inertia_dry={"roll": dry.mass * radius**2, "pitch": dry.inertia, "yaw": dry.inertia},
        )
        new["motor"].update(
            nozzle_station=scenario["rocket"]["length"],  # aft end flush, as assumed above
            propellant_station=self.propellant.cg,
            propellant_inertia={
                "roll": self.propellant.mass * self.motor_diameter**2 / 8,
                "pitch": self.propellant.inertia,
            },
            # The next three are not read by any model used here (no reference_pressure, no
            # power-on base drag); they only replace the placeholders of load_case.py.
            nozzle_exit_area=math.pi / 4 * (self.motor_diameter / 2) ** 2,
            cg_offset=0.0,
            inertia_contribution=0.0,
        )
        return new


def load_mass_model(case: str, density: float, spec: dict | None = None) -> MassModel:
    """The mass model of a case; `spec` replaces config/mass/<case>.toml."""
    if not (math.isfinite(density) and density > 0):
        raise ValueError(f"fin density must be > 0, got {density}")
    spec = read_toml("mass", case) if spec is None else spec
    case_file = read_toml("cases", case)
    motor = read_toml("motors", case_file["motor"])
    rocket = read_toml("rockets", case_file["rocket"])
    geometry = rocket["geometry"]
    length = VehicleGeometry.model_validate(geometry).total_length
    fins = fin_set(geometry, density)
    rest, scale = rest_of_rocket(spec, rocket["dry_mass"], fins, length)

    size, diameter = motor["case_length"], motor["diameter"]
    centre = length - size / 2
    tube = motor["case_mass"] * (diameter**2 / 8 + size**2 / 12)  # thin tube
    grain = motor["propellant_mass"] * (diameter**2 / 16 + size**2 / 12)  # solid cylinder
    return MassModel(
        rest=rest,
        density=density,
        case=Body(motor["case_mass"], centre, tube),
        propellant=Body(motor["propellant_mass"], centre, grain),
        motor_diameter=diameter,
        scale=scale,
        example=bool(spec.get("example", False)),
        rocket=case_file["rocket"],
    )
