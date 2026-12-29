"""The options of a controller setup: air brake, delay, weather in the prediction, opening limit."""

import math

import numpy as np
import pytest

from utils.case.load_case import airbrake_block, load_case, read_toml
from utils.controller_airbrake.closed_loop import (
    draw_sample,
    fly,
    make_law,
    make_setup,
    prediction_for,
)
from utils.controller_airbrake.error_table import table14
from utils.controller_airbrake.sensing import Estimate
from utils.flight.brake import PETAL_AREA, blunt_body_cb
from utils.flight.coast import Coast
from utils.report import flights as fl


def setup_of(case="cs1", **options):
    return make_setup(case, "default", target=2000.0, model="point", **options)


def test_air_brakes_have_the_area_of_their_petals():
    for name in ["one_set", "two_sets"]:
        brake = read_toml("airbrakes", name)
        assert brake["area_m2"] == pytest.approx(brake["petals"] * PETAL_AREA, rel=1e-3)


def test_airbrake_option_replaces_the_one_of_the_case():
    one, two = (
        load_case("cs1", "point", name)["airbrake"]["drag"]["params"]["delta_cd"]
        for name in ["one_set", "two_sets"]
    )
    assert two == pytest.approx(2.0 * one)


def test_setup_name_says_what_the_prediction_knows():
    assert setup_of()["plant"] == "M1-D2-E1-W1"
    known = setup_of(drag="linearised", atmosphere="flight", wind="flight")
    assert known["plant"] == "M1-D1-E2-W2"
    with pytest.raises(ValueError, match="atmosphere"):
        setup_of(atmosphere="standard")


def test_prediction_knows_the_weather_only_if_told():
    plain, known = setup_of(), setup_of(atmosphere="flight", wind="flight")
    sample = draw_sample(plain, 1)
    assert prediction_for(plain, sample) is plain["nominal"]
    prediction, real = prediction_for(known, sample), Coast(sample)
    assert prediction.coast.density(1000.0) == real.density(1000.0)
    assert plain["nominal"].coast.density(1000.0) != real.density(1000.0)
    assert prediction.vx(1000.0) != plain["nominal"].vx(1000.0)
    # but never the mass or the drag of the flight
    assert prediction.coast.mass == plain["nominal"].coast.mass != real.mass


def test_delay_compensation_can_be_turned_off():
    estimate = Estimate(time=5.0, height=700.0, speed=180.0, height_std=0.1, speed_std=0.1)
    seen = {}
    for compensated in [True, False]:
        controller = make_law(setup_of(delay_compensation=compensated), "C3")
        controller(estimate)
        seen[compensated] = controller.log[0][1]  # height that the law saw
    assert seen[False] == 700.0
    assert seen[True] == pytest.approx(700.0 + 0.1 * 180.0, abs=1.0)


def test_limited_opening_holds_in_plant_and_prediction():
    limit = 10e3  # Pa, low enough to matter for CS1
    free, held = setup_of(), setup_of(q_limit=limit)
    flights = [fly(s, "C3", s["scenario"], keep=True) for s in (free, held)]
    aux = flights[1]["aux"]
    allowed = np.minimum(1.0, limit / np.maximum(aux["q"], 1.0))
    assert np.all(aux["extension"] <= allowed + 1e-9)
    design = limit * 1.2 * PETAL_AREA
    assert flights[1]["largest_petal_force_n"] <= design * 1.001
    assert flights[0]["largest_petal_force_n"] > design
    state = held["nominal"].start_state
    apogees = [s["nominal"].coast.apogee(*state, extension=1.0, command=1.0) for s in (free, held)]
    assert apogees[1] > apogees[0]


def test_q_limit_defaults_to_that_of_the_petals():
    assert setup_of()["q_limit"] == read_toml("airbrakes", "one_set")["max_dynamic_pressure"]
    assert setup_of(q_limit=math.inf)["q_limit"] == math.inf


def test_blunt_body_drag_reaches_the_predictor():
    brake = read_toml("airbrakes", "one_set") | {"drag_coefficient": "blunt-body"}
    scenario = load_case("cs1", "point")
    area = scenario["rocket"]["reference_area"]
    scenario["airbrake"] = airbrake_block(brake, area)
    coast = Coast(scenario)
    for mach in [0.3, 0.8, 1.5]:
        expected = float(blunt_body_cb(mach)) * brake["area_m2"] / area
        assert coast.brake_cd(mach) == pytest.approx(expected, rel=1e-3)


def test_e95_is_the_percentile_of_the_absolute_error():
    error = np.linspace(-100.0, 50.0, 151)
    flights = [
        {
            "none": {"apogee_m": 2100.0, "apogee_full_brake_m": 1900.0, "error_m": 100.0},
            "C3": {
                "error_m": e, "seconds": [1e-3], "petal_movement": 1.0, "steps_per_call": 5.0,
                "speed_rms_m_s": 0.1,
            },
        }
        for e in error
    ]  # fmt: skip
    setup = {"target": 2000.0, "plant": "M1-D2-E1-W1", "airbrake": "one_set"}
    rows = table14(setup, ["C3"], flights)
    found = {(r["law"], r["flights"]): r["e95_m"] for r in rows}
    expected = np.percentile(np.abs(error), 95)
    assert found["C3", "all"] == found["C3", "reachable"] == pytest.approx(expected)
    assert fl.errors(error)["e95_m"] == pytest.approx(expected)


def test_reachable_flights():
    flights = {
        "none_error_m": np.array([100.0, -5.0, 300.0]),
        "full_error_m": np.array([-50.0, -90.0, 20.0]),
    }
    assert fl.groups(flights)["reachable"].tolist() == [True, False, False]
    assert fl.groups(flights)["all"].all()
