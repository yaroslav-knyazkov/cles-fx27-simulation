"""The fast coast predictor against the library's flight, and the brake config."""

import functools

import numpy as np
import pytest
from rocket_physics import api

from utils.flight.coast import Coast, flight_states
from utils.case.load_case import airbrake_block, load_case

CASES = ["cs1", "cs2a", "cs2b"]
EXTENSIONS = [0.0, 1.0]
SLOPE = 0.4  # brake drag on the rocket's reference area, fully open


@functools.cache
def library_flight(case: str, extension: float):
    """A library flight without wind: (scenario, states, its apogee above ground)."""
    scenario = load_case(case)
    # Just past the apogee; the library at 0.05 s is within 0.01 m of its 0.01 s flight here.
    scenario["integration"] = {"max_step": 0.05, "duration": 32.0}
    if extension > 0.0:
        scenario["airbrake"] = {
            "max_rate": 2.0,
            "drag": {"name": "linearized", "params": {"mach": [0, 5], "slope": [SLOPE, SLOPE]}},
        }
        scenario["control"] = {
            "law": "airbrake-fixed",
            "sample_rate_hz": 10.0,
            "gains": {"extension": extension},
        }
    result = api.run_simulation("flight", scenario)
    assert result.metrics["apogee_time"] < 31.0
    return scenario, flight_states(result, scenario), result.apogee_agl[0]


@pytest.mark.parametrize("extension", EXTENSIONS)
@pytest.mark.parametrize("case", CASES)
def test_coast_from_burnout_reaches_the_library_apogee(case, extension):
    scenario, states, apogee = library_flight(case, extension)
    k = int(np.searchsorted(states["t"], scenario["motor"]["burn_time"]))
    coast = Coast(scenario)
    predicted = coast.apogee(
        states["h"][k], states["vx"][k], states["vz"][k], extension=0.0, command=extension
    )
    assert predicted == pytest.approx(apogee, abs=1.0)


def test_open_brake_lowers_the_apogee_and_a_slow_brake_lowers_it_less():
    coast = Coast(load_case("cs1"))
    state = (400.0, 20.0, 220.0)
    closed = coast.apogee(*state, brake_cd=SLOPE)
    instant = coast.apogee(*state, brake_cd=SLOPE, extension=1.0)
    moving = coast.apogee(*state, brake_cd=SLOPE, extension=0.0, command=1.0)
    assert instant < moving < closed


def test_trajectory_ends_at_the_apogee():
    coast = Coast(load_case("cs1"))
    path = coast.trajectory(400.0, 20.0, 220.0, brake_cd=SLOPE, command=1.0)
    assert path["h"][-1] == pytest.approx(
        coast.apogee(400.0, 20.0, 220.0, brake_cd=SLOPE, command=1.0)
    )
    assert path["vz"][-1] == pytest.approx(0.0, abs=0.05)
    assert path["extension"][-1] == 1.0
    assert np.all(np.diff(path["t"]) > 0)


def test_wind_along_the_path_only_changes_the_air_speed():
    coast = Coast(load_case("cs1"))
    assert coast.apogee(400.0, 25.0, 220.0, wind=5.0) == coast.apogee(400.0, 20.0, 220.0)


def test_brake_file_becomes_the_library_block():
    block = airbrake_block(
        {"area_m2": 0.001, "drag_coefficient": 1.2, "max_rate": 2.0, "max_extension": 1.0}, 0.005
    )
    assert block["max_rate"] == 2.0
    assert block["drag"]["params"]["delta_cd"] == pytest.approx(0.24)


def test_an_uncommanded_brake_does_not_change_the_flight():
    plain = load_case("cs1")
    plain.pop("airbrake", None)
    braked = load_case("cs1")
    braked["airbrake"] = airbrake_block(
        {"area_m2": 0.001, "drag_coefficient": 1.2, "max_rate": 2.0}, 0.005
    )
    apogees = []
    for scenario in (plain, braked):
        scenario["integration"] = {"max_step": 0.05, "duration": 40.0}
        apogees.append(api.run_simulation("flight", scenario).apogee_agl[0])
    assert apogees[0] == apogees[1]
