"""Fin sizing: static margin, pitch damping and flutter along the flight, a planar check in wind.

NORMAL FORCE. The library's build-up (normal_force_coefficients): one slope C_Na,i and one
station x_i for the nose, each transition and the fin set. Optional CFD data replace the total
slope and x_cp. The library's supersonic fin slope (above Mach 1) is half of linear theory's, see
utils/case/normal_force.py; it is used here as it is.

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

PITCH DAMPING RATIO (linear, per instant), the pitch moment alone (Barrowman / Mandell):
    I a'' + C_2 a' + C_1 a = 0,  zeta = C_2 / (2 sqrt(C_1 I)) = c / (2 sqrt(k))
    k = q S C_Na (x_cp - x_cg) / I,
    c = (q S d^2 (-C_mq) / (2 V) + mdot (x_nozzle - x_cg)^2) / I
    natural frequency sqrt(k); k <= 0 means unstable: no ratio, which fails the lower limit.
Test aid only (Analysis.linear_at, not reported): the angle of attack of a planar flight also
feels the turning of the path, a' = Q - Z a with Z = (q S C_Na + T - D) / (m V).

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
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket import shapes
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients
from rocket_physics.models.mass.properties import (
    MassProperties,
    MassPropertiesConfig,
    PrincipalMoments,
)
from scipy.integrate import quad

from utils.flight import monte_carlo
from utils.post_processing import design_search
from utils.post_processing.fin_mass import MassModel
from utils.paths import CONFIG

SETTINGS_FILE = CONFIG / "design" / "fins.toml"
GAMMA = 1.4  # air
BODY_LIFT_K = 1.1  # Galejs body lift (module docstring)
# Every table and key of the settings file; anything else is a typing error.
SETTINGS_KEYS = {
    "criterion": {
        "min_static_margin_cal",
        "max_static_margin_cal",
        "incidence_deg",
        "min_incidence_margin_cal",
        "min_damping_ratio",
        "max_damping_ratio",
        "max_angle_of_attack_deg",
        "min_flutter_margin",
    },
    "window": {"speed_cutoff"},
    "material": {"density", "shear_modulus"},
    "wind": {"speed", "gust", "gust_height", "gust_ramp", "settle_angle_deg"},
    "grid": {"semispan", "root_chord", "refine", "max_step"},
}
AXIS_KEYS = {"lower", "upper", "step"}
VARIANT_KEYS = {"name", "taper", "thickness", "sweep_deg"}  # sweep_deg may be left out
FINE_STEP = 0.01  # s
PLANAR_STEP = 0.005  # s; the library refuses a step too long for the pitch oscillation
# (failure, value, limit of [criterion], the value must not be below (True) or above the limit)
CHECKS = (
    ("margin_low", "margin_min_cal", "min_static_margin_cal", True),
    ("margin_high", "margin_max_cal", "max_static_margin_cal", False),
    ("incidence_low", "margin_incidence_min_cal", "min_incidence_margin_cal", True),
    ("damping_low", "damping_min", "min_damping_ratio", True),
    ("damping_high", "damping_max", "max_damping_ratio", False),
    ("alpha", "alpha_max_deg", "max_angle_of_attack_deg", False),
    ("flutter", "flutter_margin", "min_flutter_margin", True),
)
DIMENSIONS = {  # CFD file header key -> geometry key
    "semispan_m": "semispan",
    "root_chord_m": "root_chord",
    "tip_chord_m": "tip_chord",
    "sweep_m": "sweep_length",
    "thickness_m": "thickness",
}


def _check_keys(path: Path, where: str, table: dict, wanted: set, optional: set = frozenset()):
    unknown, missing = set(table) - wanted, wanted - set(table) - set(optional)
    if unknown or missing:
        raise ValueError(f"{path}: {where}: unknown {sorted(unknown)}, missing {sorted(missing)}")


def load_settings(path: Path = SETTINGS_FILE) -> dict:
    with path.open("rb") as file:
        settings = tomllib.load(file)
    _check_keys(path, "tables", settings, {*SETTINGS_KEYS, "variant"}, {"variant"})
    for name, keys in SETTINGS_KEYS.items():
        _check_keys(path, f"[{name}]", settings[name], keys)
    for name in ["semispan", "root_chord"]:
        _check_keys(path, f"grid {name}", settings["grid"][name], AXIS_KEYS)
    for variant in settings.get("variant", []):
        _check_keys(path, "[[variant]]", variant, VARIANT_KEYS, {"sweep_deg"})
    limits, grid = settings["criterion"], settings["grid"]
    if not isinstance(grid["refine"], int):
        raise ValueError(f"{path}: refine must be a whole number, got {grid['refine']}")
    if not (math.isfinite(settings["wind"]["gust"]) and settings["wind"]["gust"] >= 0):
        raise ValueError(f"{path}: gust must not be negative")
    if not limits["incidence_deg"] < 90:
        raise ValueError(f"{path}: incidence_deg must be below 90")
    positive = {
        **limits,
        **settings["material"],
        "speed_cutoff": settings["window"]["speed_cutoff"],
        "refine": grid["refine"],
        "max_step": grid["max_step"],
        "gust_height": settings["wind"]["gust_height"],
        "gust_ramp": settings["wind"]["gust_ramp"],
        "settle_angle_deg": settings["wind"]["settle_angle_deg"],
    }
    for name, value in positive.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{path}: {name} must be > 0, got {value}")
    for low, high in [
        ("min_static_margin_cal", "max_static_margin_cal"),
        ("min_damping_ratio", "max_damping_ratio"),
    ]:
        if not limits[low] < limits[high]:
            raise ValueError(f"{path}: {low} must be below {high}")
    for name in ["semispan", "root_chord"]:
        axis = grid[name]
        if not (0 < axis["lower"] < axis["upper"] and axis["step"] > 0):
            raise ValueError(f"{path}: grid {name} needs 0 < lower < upper and step > 0")
    if not settings.get("variant"):
        raise ValueError(f"{path}: at least one [[variant]] is needed")
    for variant in settings["variant"]:
        if not (variant["taper"] >= 0 and variant["thickness"] > 0):
            raise ValueError(f"{path}: variant {variant}: taper >= 0 and thickness > 0")
    return settings


def acceptance(values: dict, limits: dict) -> list[str]:
    """The criteria a design fails; a value that is not there is not checked.

    THE place to change the methodology: values of a design in, names of failures out.
    """
    failed = []
    for failure, key, limit, lower in CHECKS:
        if key not in values:
            continue
        value = values[key]
        # A missing number (unstable rocket) fails a lower limit.
        if (not value >= limits[limit]) if lower else value > limits[limit]:
            failed.append(failure)
    return failed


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


def design_scenario(scenario: dict, model: MassModel, values: dict) -> dict:
    """The case with these fins: drag table, masses, centre of mass and inertia."""
    return model.apply(design_search.design_scenario(scenario, values))


# -- aerodynamics --------------------------------------------------------------------------------


def lift(geometry: VehicleGeometry, mach: np.ndarray):
    """(slope per rad, station m) of each lifting part of the build-up, shape (parts, mach)."""
    mach = np.atleast_1d(np.asarray(mach, dtype=float))
    parts = normal_force_coefficients(geometry, mach).components
    return np.array([p.slope for p in parts]), np.array([p.station for p in parts])


def total_normal(slope: np.ndarray, station: np.ndarray):
    """(C_Na, x_cp) of the whole rocket."""
    total = slope.sum(axis=0)
    return total, (slope * station).sum(axis=0) / total


def normal_force(geometry: VehicleGeometry, mach: np.ndarray, cfd: "CfdFin | None" = None):
    """(C_Na, x_cp of the whole rocket, part slopes and stations for the pitch damping).

    CFD data replace C_Na and x_cp. Static data say nothing about damping, so the parts keep
    the build-up's stations and all slopes are scaled by CFD C_Na / build-up C_Na.
    """
    mach = np.atleast_1d(np.asarray(mach, dtype=float))
    slope, station = lift(geometry, mach)
    cn_alpha, x_cp = total_normal(slope, station)
    if cfd is not None:
        cfd.check(geometry, mach)
        total = cfd.scale(geometry) * np.interp(mach, cfd.mach, cfd.cn_alpha)
        slope = slope * total / cn_alpha
        cn_alpha, x_cp = total, np.interp(mach, cfd.mach, cfd.x_cp)
    return cn_alpha, x_cp, slope, station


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


def static_margin_of(scenario: dict, mach, mass, cfd: "CfdFin | None" = None):
    """Calibres at these Mach numbers and rocket masses (kg)."""
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    x_cp = normal_force(geometry, mach, cfd)[1]
    x_cg = mass_properties(scenario).at(np.asarray(mass))[0]
    return (x_cp - x_cg) / geometry.reference_diameter


# -- CFD data of one fin -------------------------------------------------------------------------


@dataclass(frozen=True)
class CfdFin:
    """A file of data/aerodynamics/fin_cfd_*.csv: the whole rocket with one named fin."""

    path: Path
    rocket: str  # config/rockets/<rocket>.toml
    name: str
    dimensions: dict  # geometry key -> m
    reference_area: float
    mach: np.ndarray
    cn_alpha: np.ndarray  # per rad, whole rocket
    x_cp: np.ndarray  # m from the nose tip
    cx: np.ndarray | None
    synthetic: bool

    def scale(self, geometry: VehicleGeometry) -> float:
        return self.reference_area / geometry.reference_area

    def check(self, geometry: VehicleGeometry, mach: np.ndarray) -> None:
        """Refuse another fin, a CP outside the rocket and extrapolation."""
        for key, value in self.dimensions.items():
            if not math.isclose(getattr(geometry.fins, key), value, abs_tol=1e-5):
                raise ValueError(f"{self.path.name} is for another fin ({key} = {value})")
        if np.any(self.x_cp > geometry.total_length):
            raise ValueError(f"{self.path.name}: x_cp behind the rocket")
        if mach.min() < self.mach[0] - 1e-9 or mach.max() > self.mach[-1] + 1e-9:
            raise ValueError(
                f"{self.path.name} covers Mach {self.mach[0]:g} to {self.mach[-1]:g}; the flight "
                f"needs Mach {mach.min():.3f} to {mach.max():.3f}. No extrapolation"
            )


def read_cfd_fin(path: Path, rocket: str) -> CfdFin:
    """Header lines '# key = value' (rocket, fin, the five dimensions, reference_area_m2), then the
    columns mach,cn_alpha_per_rad,x_cp_m[,cx]. A file of another rocket than `rocket` is refused:
    the same fin on another body gives other values."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CFD fin file not found: {path}")
    header, rows = {}, []
    synthetic = "SYNTHETIC" in path.name.upper()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("#"):
            synthetic = synthetic or "SYNTHETIC" in line.upper()
            key, equals, value = line.lstrip("# ").partition("=")
            if equals:
                header[key.strip()] = value.strip()
        elif line:
            rows.append([cell.strip() for cell in line.split(",")])
    missing = [k for k in ["rocket", "fin", "reference_area_m2", *DIMENSIONS] if k not in header]
    if missing:
        raise ValueError(f"{path}: header lines missing: {missing}")
    if header["rocket"] != rocket:
        raise ValueError(f"{path}: made for rocket '{header['rocket']}', not for '{rocket}'")
    columns = ["mach", "cn_alpha_per_rad", "x_cp_m", "cx"]
    if not rows or rows[0] not in (columns, columns[:3]):
        raise ValueError(f"{path}: the column line must be '{','.join(columns[:3])}[,cx]'")
    if len(rows) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{path}: two or more complete rows are needed")
    table = np.array(rows[1:], dtype=float).T
    area = float(header["reference_area_m2"])
    mach, cn_alpha, x_cp = table[:3]
    cx = table[3] if len(table) == 4 else None
    if not (np.all(np.isfinite(table)) and math.isfinite(area) and area > 0):
        raise ValueError(f"{path}: every number must be finite, the area > 0")
    if mach[0] < 0 or np.any(np.diff(mach) <= 0):
        raise ValueError(f"{path}: Mach must be ascending and not negative")
    if np.any(cn_alpha <= 0) or np.any(x_cp <= 0):
        raise ValueError(f"{path}: cn_alpha and x_cp must be > 0")
    if cx is not None and (np.any(cx <= 0) or np.any(cx > 3)):
        raise ValueError(f"{path}: cx must be between 0 and 3")
    dimensions = {key: float(header[name]) for name, key in DIMENSIONS.items()}
    name = header["fin"]
    return CfdFin(path, rocket, name, dimensions, area, mach, cn_alpha, x_cp, cx, synthetic)


def _with_cfd_drag(scenario: dict, cfd: CfdFin) -> dict:
    flown = copy.deepcopy(scenario)
    scale = cfd.reference_area / flown["rocket"]["reference_area"]
    flown["rocket"]["aero"]["params"] = {
        "mach": cfd.mach.tolist(),
        "cx": (scale * cfd.cx).tolist(),
    }
    return flown


def cx_table(scenario: dict) -> tuple[list, list]:
    table = scenario["rocket"]["aero"]["params"]
    return table["mach"], table["cx"]


# -- along the flight ----------------------------------------------------------------------------


def _fly(scenario: dict, max_step: float, duration: float | None):
    """The point-mass flight to apogee; `duration` is a first guess that saves time."""
    if duration is not None:
        short = copy.deepcopy(scenario)
        short["integration"] = {"max_step": max_step, "duration": duration}
        result = api.run_simulation("flight", short)
        if result.metrics["apogee_time"] < duration - 1.0:
            return short, result
    return monte_carlo.to_apogee(scenario, max_step)


def _event_time(result, kind: str) -> float:
    for event in result.events.events:
        if event.kind == kind:
            return event.time
    raise ValueError(f"the flight has no {kind}: the rocket did not leave the rail")


@dataclass(frozen=True)
class Analysis:
    values: dict  # what acceptance() reads, and more
    series: dict  # from rail exit to apogee while faster than the cut-off
    apogee: float  # m above ground
    apogee_time: float
    rail_exit_time: float

    def linear_at(self, t: float, c_mq: float) -> tuple[float, float]:
        """TEST AID, not a criterion: (omega_n rad/s, decay ratio) of the angle of attack at time t
        with a constant C_mq, turning of the path included, to compare with the planar model."""
        s = self.series
        k, z, b, jet = (
            np.interp(t, s["t_s"], s[name]) for name in ["k", "z", "damping_per_c_mq", "jet"]
        )
        c = -c_mq * b + jet
        omega = math.sqrt(k + z * c)
        return omega, (z + c) / (2 * omega)


def analyse(
    scenario: dict,
    settings: dict,
    cfd: CfdFin | None = None,
    max_step: float = 0.05,
    duration: float | None = None,
) -> Analysis:
    """Margins, pitch damping and flutter along the calm point-mass flight of a design."""
    if cfd is not None and cfd.cx is not None:
        scenario = _with_cfd_drag(scenario, cfd)
    short, result = _fly(scenario, max_step, duration)
    history = api.flight_history(short, result)
    rail_exit = _event_time(result, "rail_exit")
    apogee_time = result.metrics["apogee_time"]
    cutoff = settings["window"]["speed_cutoff"]
    # The instant of rail exit itself, so that the values there do not depend on the step.
    after = (history.t > rail_exit) & (history.t <= apogee_time)
    times = np.concatenate([[rail_exit], history.t[after]])
    window = np.interp(times, history.t, history.air_speed) >= cutoff
    window[0] = True  # rail exit is always read, however slow the rocket leaves
    t = times[window]
    speed, mach, q, mass, thrust, drag = (
        np.interp(t, history.t, getattr(history, name))
        for name in ["air_speed", "mach", "dynamic_pressure", "mass", "thrust", "drag"]
    )

    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    d, area = geometry.reference_diameter, geometry.reference_area
    cn_alpha, x_cp, slope, station = normal_force(geometry, mach, cfd)
    x_cg, inertia = mass_properties(scenario).at(mass)
    pitch = inertia[:, 1, 1]
    c_mq = pitch_damping(slope, station, x_cg, d)
    motor = scenario["motor"]
    mdot = np.where(t < motor["burn_time"], motor["propellant_mass"] / motor["burn_time"], 0.0)

    k = q * area * cn_alpha * (x_cp - x_cg) / pitch
    z = (q * area * cn_alpha + thrust - drag) / (mass * speed)
    per_c_mq = q * area * d**2 / (2 * speed * pitch)
    jet = mdot * (geometry.total_length - x_cg) ** 2 / pitch
    c = -c_mq * per_c_mq + jet
    omega = np.sqrt(np.where(k > 0, k, np.nan))
    zeta = c / (2 * omega)

    fins = geometry.fins
    pressure = 2 * q / (GAMMA * mach**2)
    flutter = flutter_speed(
        speed / mach,
        pressure,
        settings["material"]["shear_modulus"],
        fins.semispan,
        fins.root_chord,
        fins.tip_chord,
        fins.thickness,
    )
    margin = (x_cp - x_cg) / d
    incidence = margin_at_incidence(
        geometry, cn_alpha, x_cp, x_cg, settings["criterion"]["incidence_deg"]
    )
    # On the rail with all the propellant, at the rail exit Mach number: information only.
    x_cg_full = mass_properties(scenario).at(np.asarray(history.mass[0]))[0]
    values = {
        "margin_min_cal": float(margin.min()),
        "margin_max_cal": float(margin.max()),
        "margin_rail_cal": float(margin[0]),
        "margin_liftoff_cal": float((x_cp[0] - x_cg_full) / d),
        "margin_incidence_min_cal": float(incidence.min()),
        "margin_incidence_rail_cal": float(incidence[0]),
        "damping_min": float(zeta.min()),
        "damping_max": float(np.max(zeta[np.isfinite(zeta)], initial=-np.inf)),
        "frequency_min_hz": float(omega.min() / (2 * math.pi)),
        "frequency_max_hz": float(np.max(omega[np.isfinite(omega)], initial=0.0) / (2 * math.pi)),
        "flutter_margin": float((flutter / speed).min()),
        "max_speed_m_s": float(speed.max()),
        "c_mq_rail": float(c_mq[0]),
        "rail_exit_speed_m_s": float(result.metrics["rail_exit_speed"]),
    }
    series = {
        "t_s": t,
        "speed_m_s": speed,
        "mach": mach,
        "margin_cal": margin,
        "margin_incidence_cal": incidence,
        "damping_ratio": zeta,
        "flutter_margin": flutter / speed,
        "k": k,
        "z": z,
        "damping_per_c_mq": per_c_mq,
        "jet": jet,
    }
    return Analysis(values, series, float(result.metrics["apogee_agl"]), apogee_time, rail_exit)


def settle_time(t, alpha_deg, gust_time: float, limit_deg: float) -> float:
    """Seconds from the gust until the angle of attack stays under the limit for 2 s (NaN: never).

    Only 2 s, because near apogee the turn of the path raises the angle again.
    """
    since = gust_time
    for time, angle in zip(t, alpha_deg, strict=True):
        if time < gust_time:
            continue
        if angle >= limit_deg:
            since = math.nan
        elif math.isnan(since):
            since = time
        elif time - since >= 2.0:
            break
    else:
        return math.nan
    return float(since - gust_time)


def planar(
    scenario: dict,
    settings: dict,
    c_mq: float,
    cfd: CfdFin | None = None,
    calm: bool = False,
    max_step: float = PLANAR_STEP,
    duration: float = 40.0,
) -> dict:
    """The planar 3DOF flight with a headwind and a gust (or calm), from the library.

    `c_mq` is one number for the whole flight: give the value at rail exit, where the gust is.
    """
    flown = copy.deepcopy(scenario)
    if cfd is not None and cfd.cx is not None:
        flown = _with_cfd_drag(flown, cfd)
    rigid = {"c_mq": c_mq}
    if cfd is not None:
        scale = cfd.reference_area / flown["rocket"]["reference_area"]
        # The table is checked over the flight window by analyse(). Below it (on the rail, near
        # apogee) the end values are held; nothing is reported from there.
        mach = np.concatenate([[0.0], cfd.mach[cfd.mach > 0], [3.0]])
        rigid["normal_force"] = "table"
        rigid["normal_force_table"] = {
            "mach": np.unique(mach).tolist(),
            "c_n_alpha": (scale * np.interp(np.unique(mach), cfd.mach, cfd.cn_alpha)).tolist(),
            "x_cp": np.interp(np.unique(mach), cfd.mach, cfd.x_cp).tolist(),
        }
    wind = settings["wind"]
    heading = flown["site"]["rail_azimuth"]  # a wind FROM the rail's heading is a headwind
    flown["environment"]["wind"] = (
        {"name": "zero", "params": {}}
        if calm
        else {
            "name": "profile",
            "params": {
                "heights_m": [wind["gust_height"], wind["gust_height"] + wind["gust_ramp"]],
                "speeds_m_s": [wind["speed"], wind["speed"] + wind["gust"]],
                "directions_from_deg": [heading, heading],
            },
        }
    )
    flown["dynamics"] = "planar"
    flown["rocket"]["rigid_body"] = rigid
    flown["integration"] = {"max_step": max_step, "duration": duration}
    result = api.run_simulation("flight", flown)
    history = api.flight_history(flown, result)

    rail_exit = _event_time(result, "rail_exit")
    above = history.height >= wind["gust_height"]
    gust_time = float(history.t[above][0]) if above.any() else math.nan
    after = (history.t >= rail_exit) & (history.t <= result.metrics["apogee_time"])
    window = after & (history.air_speed >= settings["window"]["speed_cutoff"])
    window[np.flatnonzero(after)[0]] = True  # rail exit is always read
    t = history.t[window]
    total = np.degrees(history.body["alpha_total"][window])
    settle = settle_time(t, total, gust_time, wind["settle_angle_deg"])
    return {
        "t_s": t,
        "alpha_deg": np.degrees(history.body["alpha"][window]),
        "mach": history.mach[window],
        "mass_kg": history.mass[window],
        "static_margin_cal": history.body["static_margin"][window],
        "gust_time": gust_time,
        "rail_exit_time": rail_exit,
        "alpha_max_deg": float(total.max()),
        "settle_time_s": settle,
        "rail_exit_speed_m_s": float(result.metrics["rail_exit_speed"]),
        "margin_rail_cal": float(history.body["static_margin"][window][0]),
        "apogee": float(result.metrics["apogee_agl"]),
    }


# -- the search ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """One grid point, as sent to a worker process."""

    scenario: dict
    model: MassModel
    settings: dict
    variant: dict
    semispan: float
    root_chord: float
    duration: float


def evaluate(task: Task) -> dict:
    """A row of grid.csv."""
    geometry = task.scenario["rocket"]["geometry"]
    values = fin_values(geometry, task.variant, task.semispan, task.root_chord)
    design = design_scenario(task.scenario, task.model, values)
    found = analyse(
        design, task.settings, max_step=task.settings["grid"]["max_step"], duration=task.duration
    )
    return row(task.variant["name"], design, task.model, found, task.settings)


def row(variant: str, design: dict, model: MassModel, found: Analysis, settings: dict) -> dict:
    geometry = design["rocket"]["geometry"]
    fins = geometry["fins"]
    values = found.values
    return {
        "variant": variant,
        "semispan_m": fins["semispan"],
        "root_chord_m": fins["root_chord"],
        "tip_chord_m": fins["tip_chord"],
        "sweep_m": fins["sweep_length"],
        "thickness_m": fins["thickness"],
        # past the root trailing edge, which is at the end of the motor tube
        "tip_overhang_m": max(fins["sweep_length"] + fins["tip_chord"] - fins["root_chord"], 0.0),
        "airframe_mass_kg": model.airframe(geometry).mass,  # without motor, like dry_mass
        "apogee_agl_m": found.apogee,
        **values,
        "failed": " ".join(acceptance(values, settings["criterion"])),
    }
