"""Library flights under one of our control laws (Algorithms 3 and 4 of the report).

Plant A is the library's flight, point mass or 2D, with the library's sensors and VerticalFilter.
The prediction plant is M1 (point mass), D2 (split) or D1 (linearised), E1 (ISA), W1 (no wind),
always with nominal data. Every law and the uncontrolled flight see the same samples and sensor
seeds.
"""

import functools
import time

import numpy as np
from rocket_physics import api
from rocket_physics.models.registry import ModelRegistry, register_builtin_adapters
from rocket_physics.simulations.flight import run_flight_from_scenario

from utils.case.load_case import airframe_mass, load_case, read_toml
from utils.case.target import target_apogee
from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake.controllers import LAWS
from utils.flight import monte_carlo
from utils.flight.coast import Coast, Table, flight_states, linearised_body
from utils.flight.opening import nominal_opening, state_at
from utils.flight.parallel import run_jobs

REGISTRY = ModelRegistry()
register_builtin_adapters(REGISTRY)

# What the library's control loop stores.
HISTORIES = ["estimated_height", "estimated_speed", "control_command", "airbrake_extension"]
# The settings in config/controllers/ that belong to one law.
LAW_SETTINGS = {
    "C1": [],
    "C2": ["k_p", "k_d", "k_p_factor", "k_d_factor"],
    "C3": ["bisections"],
}


def make_setup(
    case_name: str,
    controller_name: str,
    target: float | None = None,
    drag: str | None = None,
    model: str | None = None,
) -> dict:
    """Everything that is the same for all flights: nominal data only."""
    settings = read_toml("controllers", controller_name)
    if drag is not None:
        settings["drag"] = drag
    if settings["drag"] not in ("split", "linearised"):
        raise ValueError(f"drag must be 'split' or 'linearised', got {settings['drag']!r}")
    rules = read_toml("cases", case_name)["airbrake_rules"]

    scenario, nominal = controlled_scenario(case_name, settings, model)
    burn_time = scenario["motor"]["burn_time"]
    states = flight_states(nominal, scenario)
    start_state = state_at(states, nominal_opening(states, burn_time, rules))
    coast = Coast(scenario)
    linearised = settings["drag"] == "linearised"
    return {
        "case": case_name,
        "name": controller_name,
        "settings": settings,
        "scenario": scenario,
        "target": float(
            target_apogee(case_name, scenario["dynamics"]) if target is None else target
        ),
        "coast": coast,
        "vx": horizontal_speed(states, burn_time, settings["horizontal_speed"]),
        "start_state": start_state,
        "min_height": rules.get("min_height", 0.0),
        "body": linearised_body(coast, coast.mach(*start_state)) if linearised else None,
    }


def controlled_scenario(case_name: str, settings: dict, model: str | None):
    """(the case with the sensors and the timing of the controller, its nominal flight)."""
    scenario = load_case(case_name, model)
    if "airbrake" not in scenario:
        raise ValueError(f"config/cases/{case_name}.toml names no airbrake")
    scenario["control"] = {
        "law": "open-loop",  # the law is ours, given to the flight as `controller`
        "sample_rate_hz": settings["rate_hz"],
        "latency": settings["latency_s"],
        "gains": {"start_time": scenario["motor"]["burn_time"]},
        "accelerometer": settings["accelerometer"],
        "barometer": settings["barometer"],
    }
    scenario, nominal = monte_carlo.to_apogee(scenario)
    # Shorter than for the uncontrolled study: every controlled step costs time. `fly` checks
    # that each flight still reaches its apogee.
    scenario["integration"]["duration"] = 1.2 * nominal.metrics["apogee_time"] + 3.0
    return scenario, nominal


def horizontal_speed(states: dict, burn_time: float, choice: str) -> Table:
    """Horizontal speed over height, from burnout to the apogee of the nominal flight."""
    if choice == "zero":
        return Table(np.array([0.0, 1.0]), np.zeros(2), 1.0)
    burnout, top = int(np.searchsorted(states["t"], burn_time)), int(np.argmax(states["h"]))
    return Table(states["h"][burnout : top + 1], states["vx"][burnout : top + 1], 1.0)


def make_law(setup: dict, law: str):
    """A new controller (they remember their petals). The tables of C1 are computed once."""
    settings = setup["settings"]
    if law not in setup.setdefault("laws", {}):
        setup["laws"][law] = LAWS[law](
            setup["coast"],
            setup["target"],
            setup["vx"],
            rate_hz=settings["rate_hz"],
            latency=settings["latency_s"],
            start_state=setup["start_state"],
            min_height=setup["min_height"],
            body=setup["body"],
            **{name: settings[name] for name in LAW_SETTINGS[law] if name in settings},
        )
    controller = setup["laws"][law]
    controller.reset()
    return controller


def fly(setup: dict, law: str, scenario: dict, keep: bool = False) -> dict:
    """One library flight of `scenario` under `law`. keep: also the histories, for the plots."""
    controller = make_law(setup, law)
    seconds, steps_before = [], setup["coast"].steps  # not those spent on the tables and gains

    def timed(estimate):
        start = time.perf_counter()
        command = controller(estimate)
        seconds.append(time.perf_counter() - start)
        return command

    result, states, top = _library_flight(scenario, timed)
    aux = {name: result.trajectory.aux[name][0][: top + 1] for name in HISTORIES}
    t, height, speed = (states[name][: top + 1] for name in ["t", "h", "vz"])
    used = np.isfinite(aux["estimated_speed"]) & (t >= scenario["motor"]["burn_time"])

    def rms(estimated, true):
        return float(np.sqrt(np.mean((estimated - true)[used] ** 2)))

    apogee = result.apogee_agl[0]
    flight = {
        "apogee_m": apogee,
        "error_m": apogee - setup["target"],
        "petal_movement": float(np.abs(np.diff(aux["airbrake_extension"])).sum()),
        "speed_rms_m_s": rms(aux["estimated_speed"], speed),
        "height_rms_m": rms(aux["estimated_height"], height),
        "steps_per_call": (setup["coast"].steps - steps_before) / max(len(seconds), 1),
        "seconds": seconds,
    }
    if keep:
        flight |= {
            "t": t,
            "true": {"h": height, "vz": speed},
            "aux": aux,
            "log": list(controller.log),
            "predicted": [controller.predict(*row[1:]) for row in controller.log],
        }
    return flight


def fly_uncontrolled(setup: dict, scenario: dict) -> dict:
    """The same flight with the brake closed, and what a brake fully open from burnout gives."""
    result, states, _ = _library_flight(scenario, None)
    burnout = int(np.searchsorted(states["t"], scenario["motor"]["burn_time"]))
    apogee = result.apogee_agl[0]
    return {
        "apogee_m": apogee,
        "error_m": apogee - setup["target"],
        "apogee_full_brake_m": Coast(scenario).apogee(*state_at(states, burnout), command=1.0),
    }


def _library_flight(scenario: dict, controller):
    """(result, states, index of the apogee)."""
    result = run_flight_from_scenario(api.validate(scenario), REGISTRY, controller=controller)
    states = flight_states(result, scenario)
    top = int(np.argmax(states["h"]))
    if top == states["h"].size - 1:
        raise RuntimeError("still climbing at the end of the flight: raise integration.duration")
    return result, states, top


def fly_sample(setup: dict, laws: list[str], index: int) -> dict:
    """Monte Carlo sample `index` flown without control ("none") and under every law."""
    if "dispersed" not in setup:
        setup["dispersed"] = api.validate(
            add_uncertainties(setup["scenario"], airframe_mass(setup["case"]))
        )
    sample = api.monte_carlo_sample(setup["dispersed"], index).model_dump(mode="json")
    wind = sample["environment"]["wind"]["params"]
    drag, nominal_drag = (s["rocket"]["aero"]["params"]["cx"] for s in [sample, setup["scenario"]])
    inputs = {
        "sample": index,
        "wind_m_s": wind["speed_m_s"],
        "wind_from_deg": wind["direction_from_deg"],
        "drag_factor": drag[100] / nominal_drag[100],
    }
    flights = {law: fly(setup, law, sample) for law in laws}
    return {"inputs": inputs, "none": fly_uncontrolled(setup, sample), **flights}


# One setup per worker process and kind of flight.
cached_setup = functools.cache(make_setup)


def _fly_job(job: tuple) -> dict:
    arguments, laws, index = job
    return fly_sample(cached_setup(*arguments), laws, index)


def monte_carlo_flights(setup: dict, laws: list[str], samples: int, workers: int) -> list[dict]:
    """`fly_sample` for the samples 0, 1, ..."""
    drag, model = setup["settings"]["drag"], setup["scenario"]["dynamics"]
    arguments = (setup["case"], setup["name"], setup["target"], drag, model)
    return run_jobs(_fly_job, [(arguments, laws, index) for index in range(samples)], workers)
