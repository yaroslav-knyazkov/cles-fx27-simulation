"""A fin design along its flight: margins, damping and flutter, and a planar flight in wind.

PITCH DAMPING RATIO (linear, per instant), the pitch moment alone (Barrowman / Mandell):
    I a'' + C_2 a' + C_1 a = 0,  zeta = C_2 / (2 sqrt(C_1 I)) = c / (2 sqrt(k))
    k = q S C_Na (x_cp - x_cg) / I,
    c = (q S d^2 (-C_mq) / (2 V) + mdot (x_nozzle - x_cg)^2) / I
    natural frequency sqrt(k); k <= 0 means unstable: no ratio, which fails the lower limit.
Test aid only (Analysis.linear_at, not reported): the angle of attack of a planar flight also
feels the turning of the path, a' = Q - Z a with Z = (q S C_Na + T - D) / (m V).

The formulas of lift, damping and flutter: utils/post_processing/fin_models.py.
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.flight import monte_carlo
from utils.post_processing import fin_models as models
from utils.post_processing.fin_cfd import CfdFin, with_cfd_drag

GAMMA = 1.4  # air
FINE_STEP = 0.01  # s
PLANAR_STEP = 0.005  # s; the library refuses a step too long for the pitch oscillation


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


# -- point mass: margins, damping, flutter -------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    values: dict  # what fin_settings.acceptance() reads, and more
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
    scenario = with_cfd_drag(scenario, cfd)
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
    cn_alpha, x_cp, slope, station = models.normal_force(geometry, mach, cfd)
    x_cg, inertia = models.mass_properties(scenario).at(mass)
    pitch = inertia[:, 1, 1]
    c_mq = models.pitch_damping(slope, station, x_cg, d)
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
    flutter = models.flutter_speed(
        speed / mach,
        pressure,
        settings["material"]["shear_modulus"],
        fins.semispan,
        fins.root_chord,
        fins.tip_chord,
        fins.thickness,
    )
    margin = (x_cp - x_cg) / d
    incidence = models.margin_at_incidence(
        geometry, cn_alpha, x_cp, x_cg, settings["criterion"]["incidence_deg"]
    )
    # On the rail with all the propellant, at the rail exit Mach number: information only.
    x_cg_full = models.mass_properties(scenario).at(np.asarray(history.mass[0]))[0]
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


# -- planar: the angle of attack in wind ---------------------------------------------------------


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
    flown = copy.deepcopy(with_cfd_drag(scenario, cfd))
    wind = settings["wind"]
    no_wind = {"name": "zero", "params": {}}
    heading = flown["site"]["rail_azimuth"]  # a wind FROM the rail's heading is a headwind
    flown["environment"]["wind"] = no_wind if calm else _gust(wind, heading)
    flown["dynamics"] = "planar"
    flown["rocket"]["rigid_body"] = {"c_mq": c_mq, **_normal_force_table(flown, cfd)}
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
    return {
        "t_s": t,
        "alpha_deg": np.degrees(history.body["alpha"][window]),
        "mach": history.mach[window],
        "mass_kg": history.mass[window],
        "static_margin_cal": history.body["static_margin"][window],
        "gust_time": gust_time,
        "rail_exit_time": rail_exit,
        "alpha_max_deg": float(total.max()),
        "settle_time_s": settle_time(t, total, gust_time, wind["settle_angle_deg"]),
        "rail_exit_speed_m_s": float(result.metrics["rail_exit_speed"]),
        "margin_rail_cal": float(history.body["static_margin"][window][0]),
        "apogee": float(result.metrics["apogee_agl"]),
    }


def _gust(wind: dict, heading: float) -> dict:
    """A steady headwind that grows by the gust above its height."""
    return {
        "name": "profile",
        "params": {
            "heights_m": [wind["gust_height"], wind["gust_height"] + wind["gust_ramp"]],
            "speeds_m_s": [wind["speed"], wind["speed"] + wind["gust"]],
            "directions_from_deg": [heading, heading],
        },
    }


def _normal_force_table(scenario: dict, cfd: CfdFin | None) -> dict:
    """The rigid-body fields that make the flight use the CFD lift; empty without CFD.

    The table is checked over the flight window by analyse(). Below it (on the rail, near apogee)
    the end values are held; nothing is reported from there.
    """
    if cfd is None:
        return {}
    scale = cfd.reference_area / scenario["rocket"]["reference_area"]
    mach = np.unique(np.concatenate([[0.0], cfd.mach[cfd.mach > 0], [3.0]]))
    return {
        "normal_force": "table",
        "normal_force_table": {
            "mach": mach.tolist(),
            "c_n_alpha": (scale * np.interp(mach, cfd.mach, cfd.cn_alpha)).tolist(),
            "x_cp": np.interp(mach, cfd.mach, cfd.x_cp).tolist(),
        },
    }
