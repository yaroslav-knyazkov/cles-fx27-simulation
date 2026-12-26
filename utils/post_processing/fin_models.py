"""The formulas of the fin sizing: lift, body lift, pitch damping, flutter, mass of a design.

NORMAL FORCE. The same as in the 2D runs (utils/case/normal_force.py): the library's build-up, with
the fins at 4/beta above Mach 1. One slope C_Na,i and one station x_i for the nose, each transition
and the fin set. Optional CFD data replace the total slope and x_cp.

PITCH DAMPING DERIVATIVE (an input of the library's planar model). The library's moment is
    M = q S d (d / 2V) C_mq Q                        (dynamics/loads.py _damping; Q = pitch rate)
A lifting part at arm l_i = x_i - x_cg behind the centre of mass sees the extra angle of attack
Q l_i / V, so it makes the force q S C_Na,i Q l_i / V and the moment -q S C_Na,i Q l_i^2 / V.
Equating the sum with M:
    C_mq = -2 sum_i C_Na,i (l_i / d)^2
This is the quasi-steady component build-up (the tail term of C_mq in Nelson, Flight Stability
and Automatic Control, ch. 3, here with d as the reference length), from memory, not checked
against the book. Nose and transitions are taken the same way, lumped at their own centre of
pressure: an approximation. Body cross-flow drag (quadratic in Q) is left out. Jet damping is
separate (the library has it).

BODY LIFT AT INCIDENCE (a second static margin; the one above is the zero-incidence one). Galejs
form, as used by OpenRocket:
    C_N,body = K (A_plan / A_ref) sin^2(a),   K = 1.1,  acting at the planform centroid of the body
A_plan = silhouette area of nose, tubes and transitions (no fins). Source: equations (3.26) and
(3.27) of the OpenRocket thesis as quoted in rocket-physics dev/docs/openrocket-aero-proposal.md,
section 3.1 "Extension 2". That OpenRocket's code uses the same K is from memory (no source copy
here). The rest of the lift is taken as C_Na a (a in rad), added at x_cp; with CFD data the body
lift is added on top of the zero-incidence CFD values. The planar flight does NOT have body lift
(the library has none).

FLUTTER. NACA TN 4197 (Martin 1958) in the simplified form used by rocketry, with the
correction of the factor 2 of Apogee newsletter 291. FROM MEMORY, check before relying on it:
    V_f = a sqrt( G (AR + 2) (t/c)^3 / (1.337 AR^3 P (taper + 1)) )
AR = semispan^2 / area of one fin, c = root chord, P = static pressure. (Newsletter 291 has a
further 2 in the denominator, which gives a speed sqrt(2) too high.) Weak points: thin isotropic
plate with its centre of mass at mid chord, subsonic, sweep and fin mounting ignored; a
composite has no single shear modulus. A SCREENING check only.
"""

import copy
import math

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket import shapes
from rocket_physics.models.mass.properties import (
    MassProperties,
    MassPropertiesConfig,
    PrincipalMoments,
)
from scipy.integrate import quad

from utils.case.load_case import read_toml
from utils.case.mass_layout import MassModel, mass_model
from utils.case.normal_force import normal_force_table, part_lift, total_lift
from utils.post_processing import design_search
from utils.post_processing.fin_cfd import CfdFin

BODY_LIFT_K = 1.1  # Galejs body lift (module docstring)


# -- the design ----------------------------------------------------------------------------------


def fin_values(geometry: dict, variant: dict, semispan: float, root_chord: float) -> dict:
    """The design variables (utils/post_processing/design_search.py) of one fin of a variant."""
    present = design_search.design_values(geometry)
    if "sweep_deg" in variant:
        sweep = semispan * math.tan(math.radians(variant["sweep_deg"]))
    else:
        sweep = semispan * present["fin_sweep_length"] / present["fin_semispan"]
    return {
        **present,
        "fin_semispan": semispan,
        "fin_root_chord": root_chord,
        "fin_tip_chord": variant["taper"] * root_chord,
        "fin_sweep_length": sweep,
        "fin_thickness": variant["thickness"],
    }


def load_mass_model(case: str) -> MassModel:
    """The masses of the rocket and motor of a case, as in the 2D runs."""
    files = read_toml("cases", case)
    return mass_model(read_toml("rockets", files["rocket"]), read_toml("motors", files["motor"]))


def design_scenario(scenario: dict, model: MassModel, values: dict) -> dict:
    """The case with these fins: drag table, masses, centre of mass and inertia."""
    design = copy.deepcopy(design_search.design_scenario(scenario, values))
    geometry = design["rocket"]["geometry"]
    rocket, motor = model.fields(geometry)
    rocket["rigid_body"] |= {
        "normal_force": "table",
        "normal_force_table": normal_force_table(geometry),
    }
    design["rocket"] |= {"dry_mass": model.dry(geometry).mass, **rocket}
    design["motor"] |= motor
    return design


def mass_properties(scenario: dict) -> MassProperties:
    """The library's centre of mass and inertia over the mass state."""
    rocket, motor = scenario["rocket"], scenario["motor"]
    return MassProperties(
        MassPropertiesConfig(
            dry_mass_kg=rocket["dry_mass"],
            dry_cg_m=rocket["cg_dry"],
            dry_inertia=PrincipalMoments(**rocket["inertia_dry"]),
            propellant_mass_kg=motor["propellant_mass"],
            propellant_station_m=motor["propellant_station"],
            propellant_inertia=PrincipalMoments(
                **motor["propellant_inertia"], yaw=motor["propellant_inertia"]["pitch"]
            ),
        )
    )


# -- lift ----------------------------------------------------------------------------------------


def normal_force(geometry: VehicleGeometry, mach: np.ndarray, cfd: CfdFin | None = None):
    """(C_Na, x_cp of the whole rocket, part slopes and stations for the pitch damping).

    CFD data replace C_Na and x_cp. Static data say nothing about damping, so the parts keep
    the build-up's stations and all slopes are scaled by CFD C_Na / build-up C_Na.
    """
    mach = np.atleast_1d(np.asarray(mach, dtype=float))
    slope, station = part_lift(geometry, mach)
    cn_alpha, x_cp = total_lift(slope, station)
    if cfd is not None:
        cfd.check(geometry, mach)
        total = cfd.scale(geometry) * np.interp(mach, cfd.mach, cfd.cn_alpha)
        slope = slope * total / cn_alpha
        cn_alpha, x_cp = total, np.interp(mach, cfd.mach, cfd.x_cp)
    return cn_alpha, x_cp, slope, station


def static_margin_of(scenario: dict, mach, mass, cfd: CfdFin | None = None):
    """Calibres at these Mach numbers and rocket masses (kg)."""
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    x_cp = normal_force(geometry, mach, cfd)[1]
    x_cg = mass_properties(scenario).at(np.asarray(mass))[0]
    return (x_cp - x_cg) / geometry.reference_diameter


def body_planform(geometry: VehicleGeometry) -> tuple[float, float]:
    """(silhouette area m^2, its centroid m from the nose tip) of the body without fins."""
    nose = geometry.nose

    def radius(x):
        return shapes.radius_at(
            nose.shape, nose.shape_parameter, nose.length, nose.base_diameter / 2, x
        )

    area = 2 * quad(radius, 0.0, nose.length)[0]
    moment = 2 * quad(lambda x: x * radius(x), 0.0, nose.length)[0]
    start = nose.length
    parts = [
        geometry.forward_tube,
        geometry.mid_transition,
        geometry.aft_tube,
        geometry.tail_transition,
    ]
    for part in parts:
        if part is None:
            continue
        if hasattr(part, "fore_diameter"):
            if part.shape != "conical":
                raise ValueError("body lift: only conical transitions are handled")
            fore, aft = part.fore_diameter, part.aft_diameter
        else:
            fore = aft = part.diameter
        own = part.length * (fore + aft) / 2
        area += own
        moment += own * (start + part.length * (fore + 2 * aft) / (3 * (fore + aft)))
        start += part.length
    return area, moment / area


def margin_at_incidence(geometry: VehicleGeometry, cn_alpha, x_cp, x_cg, incidence_deg: float):
    """Static margin in calibres at this angle of attack, with body lift (module docstring)."""
    angle = math.radians(incidence_deg)
    area, x_body = body_planform(geometry)
    linear = cn_alpha * angle
    body = BODY_LIFT_K * area / geometry.reference_area * math.sin(angle) ** 2
    centre = (linear * x_cp + body * x_body) / (linear + body)
    return (centre - x_cg) / geometry.reference_diameter


# -- damping and flutter -------------------------------------------------------------------------


def pitch_damping(slope: np.ndarray, station: np.ndarray, x_cg, diameter: float):
    """C_mq (module docstring)."""
    return -2.0 * (slope * ((station - x_cg) / diameter) ** 2).sum(axis=0)


def flutter_speed(
    speed_of_sound, pressure, shear_modulus, semispan, root_chord, tip_chord, thickness
):
    """m/s (module docstring)."""
    aspect = semispan**2 / (semispan * (root_chord + tip_chord) / 2)
    stiffness = shear_modulus * (aspect + 2) * (thickness / root_chord) ** 3
    load = 1.337 * aspect**3 * pressure * (tip_chord / root_chord + 1)
    return speed_of_sound * np.sqrt(stiffness / load)
