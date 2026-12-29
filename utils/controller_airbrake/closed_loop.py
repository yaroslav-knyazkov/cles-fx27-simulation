"""Flights under one of our control laws (Algorithms 3 and 4 of the report).

Plant A is a point mass (utils/flight/plant.py, the library's flight in fast code) or the library's
2D flight, with noisy sensors and a vertical Kalman filter. The prediction plant is M1 (point mass)
with nominal mass and drag, and these options:
    drag        "linearised" D1, "split" D2
    atmosphere  "isa" E1, "flight" E2: the real atmosphere of that flight
    wind        "zero" W1, "flight" W2: the real wind of that flight
E2 and W2 are perfect knowledge of the weather, so they show the best case. With W2 the horizontal
speed over height comes from the nominal rocket flown in the wind of that flight.
Every law and the uncontrolled flight see the same samples and sensor seeds.
"""

import copy
import functools
import math
import time
from dataclasses import dataclass

import numpy as np
from rocket_physics import api
from rocket_physics.models.registry import ModelRegistry, register_builtin_adapters
from rocket_physics.simulations.flight import run_flight_from_scenario

from utils.case.load_case import airframe_mass, load_case, opening_limit, petal_count, read_toml
from utils.case.target import target_apogee
from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake.controllers import LAWS
from utils.controller_airbrake.loop import Loop
from utils.controller_airbrake.sensing import ISA, ValidState
from utils.flight import monte_carlo
from utils.flight.coast import Coast, Table, flight_states, linearised_body, wind_of
from utils.flight.opening import first_allowed, nominal_opening, state_at
from utils.flight.parallel import run_jobs
from utils.flight.plant import Plant

REGISTRY = ModelRegistry()
register_builtin_adapters(REGISTRY)

# The settings in config/controllers/ that belong to one law.
LAW_SETTINGS = {
    "C1": [],
    "C2": ["k_p", "k_d", "k_p_factor", "k_d_factor"],
    "C3": ["bisections"],
}
CHOICES = {
    "drag": {"linearised": "D1", "split": "D2"},
    "atmosphere": {"isa": "E1", "flight": "E2"},
    "wind": {"zero": "W1", "flight": "W2"},
    "barometer_profile": {"isa": "", "flight": ""},
}


@dataclass
class Prediction:
    """What the controller predicts with in one flight."""

    coast: Coast
    vx: Table  # horizontal speed through the air over height
    start_state: tuple[float, float, float]  # nominal state at the earliest opening moment
    body: Table | None  # c(M); None: the nominal one


def setup_name(settings: dict) -> str:
    """E.g. M1-D2-E1-W1."""
    parts = [CHOICES[part][settings[part]] for part in ["drag", "atmosphere", "wind"]]
    return "-".join(["M1", *parts])


def make_setup(
    case_name: str,
    controller_name: str,
    target: float | None = None,
    model: str | None = None,
    airbrake: str | None = None,
    q_limit: float | None = None,
    **changes,
) -> dict:
    """Everything that is the same for all flights.

    airbrake  name in config/airbrakes/ (None: the case's)
    q_limit   Pa, limit of the opening (None: `max_dynamic_pressure` of the air brake)
    changes  settings that replace those of config/controllers/<controller_name>.toml
    """
    settings = read_toml("controllers", controller_name)
    settings |= {name: value for name, value in changes.items() if value is not None}
    for name, choices in CHOICES.items():
        if settings[name] not in choices:
            raise ValueError(f"{name} must be one of {list(choices)}, got {settings[name]!r}")
    case = read_toml("cases", case_name)
    airbrake = airbrake or case.get("airbrake")
    if airbrake is None:
        raise ValueError(f"config/cases/{case_name}.toml names no airbrake")

    scenario, max_step = controlled_scenario(case_name, settings, model, airbrake)
    setup = {
        "case": case_name,
        "name": controller_name,
        "airbrake": airbrake,
        "settings": settings,
        "plant": setup_name(settings),
        "scenario": scenario,
        "max_step": max_step,
        "rules": case["airbrake_rules"],
        "q_limit": _limit(scenario, airbrake) if q_limit is None else q_limit,
        "petals": petal_count(airbrake),
        "valid": ValidState(**settings.get("valid_state", {})),
        "fail_safe": settings.get("fail_safe_opening", 1.0),
        "target": float(
            target_apogee(case_name, scenario["dynamics"]) if target is None else target
        ),
    }
    setup["nominal"] = predict_with(setup, scenario["environment"])
    return setup


def _limit(scenario: dict, airbrake: str) -> float:
    """The opening limit of the brake (Pa). The library's 2D flight cannot apply it."""
    limit = opening_limit(airbrake)
    if scenario["dynamics"] != "point" and math.isfinite(limit):
        print(f"note: 2D flies {airbrake} without its opening limit")
        return math.inf
    return limit


def controlled_scenario(
    case_name: str, settings: dict, model: str | None, airbrake: str
) -> tuple[dict, float]:
    """(the case with the sensors and the timing of the controller, its largest time step)."""
    scenario = load_case(case_name, model, airbrake)
    burn_time = scenario["motor"]["burn_time"]
    scenario["control"] = {
        "law": "open-loop",  # the law is ours, given to the flight as `controller`
        "sample_rate_hz": settings["rate_hz"],
        "latency": settings["latency_s"],
        "gains": {"start_time": burn_time},
        "accelerometer": settings["accelerometer"],
        "barometer": settings["barometer"],
    }
    max_step = read_toml("cases", case_name).get("monte_carlo_max_step", monte_carlo.MC_MAX_STEP)
    if scenario["dynamics"] == "point":
        apogee_time = Plant(scenario).fly(max_step=max_step)["apogee_time"]
    else:
        for name in ["atmosphere", "wind", "barometer_profile"]:
            if name in settings and CHOICES[name][settings[name]] in ("E2", "W2"):
                raise NotImplementedError("the weather of the flight is for the point mass only")
        scenario, nominal = monte_carlo.to_apogee(scenario)
        apogee_time = nominal.metrics["apogee_time"]
    # Only a little longer than the climb: a controlled flight is cut off at its apogee.
    scenario["integration"]["duration"] = 1.3 * apogee_time + 5.0
    return scenario, max_step


# -- the prediction plant ----------------------------------------------------------------------


def predict_with(setup: dict, environment: dict) -> Prediction:
    """The prediction plant of the nominal rocket in this weather."""
    scenario = copy.deepcopy(setup["scenario"])
    scenario["environment"] = environment
    burn_time = scenario["motor"]["burn_time"]
    if scenario["dynamics"] == "point":
        states = plant_states(Plant(scenario).fly(max_step=setup["max_step"]), scenario)
    else:
        states = flight_states(monte_carlo.to_apogee(scenario)[1], scenario)
    start_state = state_at(states, nominal_opening(states, burn_time, setup["rules"]))
    coast = Coast(scenario, q_limit=setup["q_limit"])
    linearised = setup["settings"]["drag"] == "linearised"
    return Prediction(
        coast=coast,
        vx=horizontal_speed(states, burn_time, setup["settings"]["horizontal_speed"]),
        start_state=start_state,
        body=linearised_body(coast, coast.mach(*start_state)) if linearised else None,
    )


def prediction_for(setup: dict, scenario: dict) -> Prediction:
    """The prediction plant for this flight: the nominal one, or with the weather of the flight."""
    settings, nominal, real = setup["settings"], setup["scenario"], scenario["environment"]
    if settings["atmosphere"] == "isa" and settings["wind"] == "zero":
        return setup["nominal"]
    known = copy.deepcopy(nominal["environment"])
    if settings["atmosphere"] == "flight":
        known["atmosphere"] = real["atmosphere"]
    if settings["wind"] == "flight":
        known["wind"] = real["wind"]
    if setup.get("known") != known:  # the laws of one flight share it
        setup["known"], setup["known_prediction"] = known, predict_with(setup, known)
    return setup["known_prediction"]


def plant_states(flight: dict, scenario: dict) -> dict:
    """{t, h, vx, vz} of a flight of plant A; vx is the horizontal speed through the air."""
    north, east = wind_of(scenario)
    vx = np.hypot(flight["vn"] - north, flight["ve"] - east)
    return {"t": flight["t"], "h": flight["h"], "vx": vx, "vz": flight["vz"]}


def horizontal_speed(states: dict, burn_time: float, choice: str) -> Table:
    """Horizontal speed over height, from burnout to the apogee of the nominal flight."""
    if choice == "zero":
        return Table(np.array([0.0, 1.0]), np.zeros(2), 1.0)
    burnout, top = int(np.searchsorted(states["t"], burn_time)), int(np.argmax(states["h"]))
    return Table(states["h"][burnout : top + 1], states["vx"][burnout : top + 1], 1.0)


def make_law(setup: dict, law: str, prediction: Prediction | None = None):
    """A new controller (they remember their petals). With the nominal prediction plant, the
    tables of C1 are computed once."""
    settings, prediction = setup["settings"], prediction or setup["nominal"]
    known = setup.setdefault("laws", {})
    if law not in known or known[law][0] is not prediction:
        controller = LAWS[law](
            prediction.coast,
            setup["target"],
            prediction.vx,
            rate_hz=settings["rate_hz"],
            latency=settings["latency_s"],
            start_state=prediction.start_state,
            min_height=setup["rules"].get("min_height", 0.0),
            body=prediction.body,
            compensate=settings["delay_compensation"],
            valid=setup["valid"],
            fail_safe=setup["fail_safe"],
            **{name: settings[name] for name in LAW_SETTINGS[law] if name in settings},
        )
        known[law] = (prediction, controller)
    controller = known[law][1]
    controller.reset()
    return controller


# -- the flights -------------------------------------------------------------------------------


def fly(setup: dict, law: str, scenario: dict, keep: bool = False, **loop_options) -> dict:
    """One flight of `scenario` under `law`. keep: also the histories, for the plots.
    loop_options: start_time, lost, blocked, wind (see utils/controller_airbrake/loop.py)."""
    prediction = prediction_for(setup, scenario)
    controller = make_law(setup, law, prediction)
    seconds, steps_before = [], prediction.coast.steps  # not those spent on tables and gains

    def timed(estimate):
        start = time.perf_counter()
        command = controller(estimate)
        seconds.append(time.perf_counter() - start)
        return command

    flown = _controlled_flight(setup, scenario, timed, **loop_options)
    used = np.isfinite(flown["estimated_speed"]) & (flown["t"] >= scenario["motor"]["burn_time"])

    def rms(estimated, true):
        return float(np.sqrt(np.mean((flown[estimated] - flown[true])[used] ** 2)))

    flight = {
        "apogee_m": flown["apogee"],
        "error_m": flown["apogee"] - setup["target"],
        "petal_movement": float(np.abs(np.diff(flown["extension"])).sum()),
        "largest_petal_force_n": largest_petal_force(setup, scenario, flown),
        "speed_rms_m_s": rms("estimated_speed", "vz"),
        "height_rms_m": rms("estimated_height", "h"),
        "invalid_calls": controller.invalid_calls,
        "steps_per_call": (prediction.coast.steps - steps_before) / max(len(seconds), 1),
        "seconds": seconds,
    }
    if keep:
        flight |= {
            "t": flown["t"],
            "true": {"h": flown["h"], "vz": flown["vz"]},
            "aux": flown,
            "log": list(controller.log),
            "predicted": lambda: [controller.predict(*row[1:]) for row in flight["log"]],
        }
    return flight


def _controlled_flight(setup: dict, scenario: dict, controller, wind=None, **loop_options) -> dict:
    """Histories up to the apogee under names that do not depend on the model of plant A."""
    if scenario["dynamics"] != "point":
        return _library_flight(scenario, controller)
    profile = setup["settings"]["barometer_profile"]
    loop = Loop(
        scenario,
        controller,
        **({"start_time": scenario["motor"]["burn_time"]} | loop_options),
        assumed_atmosphere=ISA if profile == "isa" else None,
        q_limit=setup["q_limit"],
        valid=setup["valid"],
    )
    flight = Plant(scenario, wind).fly(
        loop, setup["max_step"], scenario["integration"]["duration"]
    )
    estimated = {f"estimated_{name}": np.array(values) for name, values in loop.log.items()}
    return flight | estimated | {"control_command": flight["command"]}


def _library_flight(scenario: dict, controller) -> dict:
    """The same from the library's flight (2D)."""
    result = run_flight_from_scenario(api.validate(scenario), REGISTRY, controller=controller)
    states = flight_states(result, scenario)
    top = int(np.argmax(states["h"]))
    if top == states["h"].size - 1:
        raise RuntimeError("still climbing at the end of the flight: raise integration.duration")
    flight = {name: values[: top + 1] for name, values in states.items()}
    if controller is not None:
        names = ["estimated_height", "estimated_speed", "control_command", "airbrake_extension"]
        flight |= {name: result.trajectory.aux[name][0][: top + 1] for name in names}
        flight["extension"] = flight.pop("airbrake_extension")
    return flight | {"apogee": float(result.apogee_agl[0])}


def largest_petal_force(setup: dict, scenario: dict, flown: dict) -> float:
    """Largest drag of one petal (N): q c_b A_petal delta, the drag of the brake shared equally."""
    if "q" not in flown:
        return math.nan  # the 2D flight does not keep it
    coast = setup["nominal"].coast
    speed = np.hypot(np.hypot(flown["vn"], flown["ve"]), flown["vz"])
    open_ = np.nonzero(flown["extension"] > 0.0)[0]
    forces = [
        flown["q"][i]
        * coast.brake_cd(speed[i] / coast.sound(flown["h"][i]))
        * coast.area
        * flown["extension"][i]
        for i in open_
    ]
    return float(max(forces, default=0.0)) / setup["petals"]


def fly_uncontrolled(setup: dict, scenario: dict) -> dict:
    """The same flight with the brake closed, and with the brake fully open from the earliest
    allowed moment on."""
    if scenario["dynamics"] == "point":
        flight = Plant(scenario).fly(
            max_step=setup["max_step"], duration=scenario["integration"]["duration"]
        )
        states = plant_states(flight, scenario)
    else:
        flight = states = _library_flight(scenario, None)
    apogee = flight["apogee"]
    first = first_allowed(states, scenario["motor"]["burn_time"], setup["rules"])
    braked = apogee
    if first is not None:
        coast = Coast(scenario, q_limit=setup["q_limit"])
        braked = coast.apogee(*state_at(states, first), command=1.0)
    return {
        "apogee_m": apogee,
        "error_m": apogee - setup["target"],
        "apogee_full_brake_m": braked,
    }


def draw_sample(setup: dict, index: int) -> dict:
    """The scenario of Monte Carlo sample `index`. The point mass also varies the atmosphere."""
    if "dispersed" not in setup:
        scenario = setup["scenario"]
        weather = scenario["dynamics"] == "point"
        setup["dispersed"] = api.validate(
            add_uncertainties(scenario, airframe_mass(setup["case"]), weather=weather)
        )
    return api.monte_carlo_sample(setup["dispersed"], index).model_dump(mode="json")


def sample_inputs(setup: dict, sample: dict, index: int) -> dict:
    """What was drawn for the sample, for the tables."""
    environment = sample["environment"]
    drag, nominal_drag = (s["rocket"]["aero"]["params"]["cx"] for s in [sample, setup["scenario"]])
    return {
        "sample": index,
        "wind_m_s": environment["wind"]["params"]["speed_m_s"],
        "wind_from_deg": environment["wind"]["params"]["direction_from_deg"],
        "drag_factor": drag[100] / nominal_drag[100],
        "temperature_offset_k": environment["atmosphere"]["params"].get("temperature_offset_k", 0.0),
    }


def fly_sample(setup: dict, laws: list[str], index: int) -> dict:
    """Monte Carlo sample `index` flown without control ("none") and under every law."""
    sample = draw_sample(setup, index)
    flights = {law: fly(setup, law, sample) for law in laws}
    return {
        "inputs": sample_inputs(setup, sample, index),
        "none": fly_uncontrolled(setup, sample),
        **flights,
    }


# A few setups per worker process.
_cached = functools.lru_cache(maxsize=4)(lambda arguments: make_setup(**dict(arguments)))


def cached_setup(arguments: dict) -> dict:
    """`make_setup(**arguments)`, made once per process."""
    return _cached(tuple(sorted(arguments.items())))


def _fly_job(job: tuple) -> dict:
    arguments, laws, index = job
    return fly_sample(cached_setup(arguments), laws, index)


def monte_carlo_flights(arguments: dict, laws: list[str], samples, workers: int) -> list[dict]:
    """`fly_sample` for every index of `samples`; arguments: those of `make_setup`."""
    return run_jobs(_fly_job, [(arguments, laws, i) for i in samples], workers, chunksize=5)
