"""Part 5 of the report task: controlled flights in which something is different from the plan.

A variant is a dict with any of
    start         when the controller starts: "burnout" (the true one), "timer" or "acceleration"
                  (utils/controller_airbrake/detection.py). Default "burnout".
    burn_factor   the burn takes this many times longer, with the same impulse
    lost          {sensor: s after the true burnout at which it stops}
    blocked       opening at which the petals are stuck from the start on
    gust_m_s      standard deviation of the turbulence
    valid         settings of [valid_state] to replace
    fail_safe     opening without a valid state
    detection     settings of [detection] in config/controllers/ to replace
    detect_only   True: no controlled flight
"""

import copy
import dataclasses
import math
import tomllib

import numpy as np

from utils.controller_airbrake.closed_loop import cached_setup, draw_sample, fly, fly_uncontrolled
from utils.controller_airbrake.detection import Detector
from utils.controller_airbrake.loop import Loop
from utils.flight.coast import wind_of
from utils.flight.gusts import gusty_wind
from utils.flight.parallel import run_jobs
from utils.flight.plant import Plant
from utils.paths import CONFIG

NEVER = 1e6  # s, start time of a controller that never starts


def fly_variants(
    arguments: dict, law: str, variants: list[dict], samples: int, workers: int
) -> list[list[dict]]:
    """[flight][variant] -> row, for the flights 0, 1, ..."""
    jobs = [(arguments, law, variants, index) for index in range(samples)]
    return run_jobs(_job, jobs, workers, chunksize=5)


def _job(job: tuple) -> list[dict]:
    arguments, law, variants, index = job
    setup = cached_setup(arguments)
    sample = draw_sample(setup, index)
    free = fly_uncontrolled(setup, sample)
    known = {
        "none_error_m": free["error_m"],
        "full_error_m": free["apogee_full_brake_m"] - setup["target"],
    }
    return [known | fly_variant(setup, law, sample, variant) for variant in variants]


def fly_variant(setup: dict, law: str, sample: dict, variant: dict) -> dict:
    """One flight: its apogee error, and what the detection and the filter did."""
    scenario = with_burn_time(sample, variant.get("burn_factor", 1.0))
    burnout = scenario["motor"]["burn_time"]
    wind = None
    if variant.get("gust_m_s"):
        with (CONFIG / "weather" / "gusts.toml").open("rb") as file:
            length = tomllib.load(file)["length_scale_m"]
        wind = gusty_wind(wind_of(scenario), scenario["seed"], variant["gust_m_s"], length)

    row, start = {}, burnout
    if variant.get("detect_only") or variant.get("start", "burnout") != "burnout":
        found = detect(setup, scenario, wind, **variant.get("detection", {}))
        row = {f"{name}_s": value for name, value in found.items()}
        if variant.get("detect_only"):
            return row
        start = found[variant["start"]]
        start = NEVER if math.isnan(start) else start

    # A copy: the laws of the setup keep the rule they were made with.
    if "valid" in variant or "fail_safe" in variant:
        setup = {name: value for name, value in setup.items() if name != "laws"}
        setup["valid"] = dataclasses.replace(setup["valid"], **variant.get("valid", {}))
        setup["fail_safe"] = variant.get("fail_safe", setup["fail_safe"])
    lost = {name: burnout + after for name, after in variant.get("lost", {}).items()}
    flight = fly(
        setup, law, scenario, keep=True,
        start_time=start, lost=lost, blocked=variant.get("blocked"), wind=wind,
    )  # fmt: skip
    return row | {
        "error_m": flight["error_m"],
        "invalid_calls": flight["invalid_calls"],
        **filter_quality(flight, burnout),
    }


def with_burn_time(sample: dict, factor: float) -> dict:
    """The sample with a longer (factor > 1) or shorter burn of the same impulse."""
    if factor == 1.0:
        return sample
    scenario = copy.deepcopy(sample)
    motor = scenario["motor"]
    motor["burn_time"] *= factor
    motor["thrust_curve"]["t"] = [t * factor for t in motor["thrust_curve"]["t"]]
    motor["thrust_curve"]["F"] = [f / factor for f in motor["thrust_curve"]["F"]]
    return scenario


def detect(setup: dict, scenario: dict, wind=None, **changes) -> dict:
    """Times (s) at which lift-off and burnout happen and are detected, NaN if they are not. Flown
    with closed petals; the readings are those of the controlled flight. The burn time that the
    timer knows is the nominal one. changes: settings of [detection] to replace."""
    detector = Detector(
        setup["scenario"]["motor"]["burn_time"],
        setup["scenario"]["site"]["rail_elevation"],
        **(setup["settings"]["detection"] | changes),
    )
    loop = Loop(scenario, lambda estimate: 0.0, start_time=NEVER, detector=detector)
    flight = Plant(scenario, wind).fly(
        loop, setup["max_step"], scenario["integration"]["duration"]
    )
    moving = np.nonzero(flight["vz"] > 0.0)[0]
    times = {
        "true_liftoff": flight["t"][max(int(moving[0]) - 1, 0)],
        "true_burnout": scenario["motor"]["burn_time"],
        "liftoff": detector.liftoff,
        "timer": detector.timer,
        "acceleration": detector.burnout,
    }
    return {name: math.nan if t is None else float(t) for name, t in times.items()}


def filter_quality(flight: dict, burnout: float) -> dict:
    """Spread the filter gives and its true error, from burnout to the apogee."""
    aux, true = flight["aux"], flight["true"]
    used = np.isfinite(aux["estimated_speed"]) & (flight["t"] >= burnout)
    if not used.any():
        return {}
    row = {}
    for name, state in [("height", "h"), ("speed", "vz")]:
        error = np.abs(aux[f"estimated_{name}"] - true[state])[used]
        row[f"{name}_std_max"] = float(aux[f"estimated_{name}_std"][used].max())
        row[f"{name}_error_rms"] = float(np.sqrt(np.mean(error**2)))
        row[f"{name}_error_max"] = float(error.max())
    return row


def column(rows: list[list[dict]], variant: int, name: str) -> np.ndarray:
    """One value of one variant over the flights."""
    return np.array([flight[variant].get(name, np.nan) for flight in rows], dtype=float)


def reachable(rows: list[list[dict]]) -> np.ndarray:
    """The flights that the petals can bring to the target, in the plain case."""
    return (column(rows, 0, "none_error_m") >= 0.0) & (column(rows, 0, "full_error_m") <= 0.0)
