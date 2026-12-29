"""Target apogee, required brake size (Algorithm 2) and the area conversion."""

import numpy as np
import pytest

from utils.case import target
from utils.case.load_case import airframe_mass, load_case, read_toml
from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake import sizing, sizing_study
from utils.flight import monte_carlo, opening
from utils.flight.coast import Coast

STATE = (400.0, 20.0, 220.0)  # about CS1 at burnout: height, horizontal speed, speed up
C_B = read_toml("airbrakes", "v1")["drag_coefficient"]


@pytest.fixture(scope="module")
def coast():
    return Coast(load_case("cs1"))


def drag_model(name, coast):
    return sizing.DragModel(name, coast, mach_0=0.65, c_b=C_B)


def write_summary(folder, mean):
    path = folder / "cs1" / "point" / "uncontrolled"
    path.mkdir(parents=True)
    (path / "summary.csv").write_text(f"nominal_apogee_m,mean_m\n1,{mean}\n")


@pytest.mark.parametrize(("mean", "expected"), [(2000.0, 1800.0), (3350.0, 3015.0)])
def test_cspace_target_is_not_capped_at_the_height_limit(tmp_path, monkeypatch, mean, expected):
    monkeypatch.setattr(target, "OUTPUT", tmp_path)
    write_summary(tmp_path, mean)
    assert target.target_apogee("cs1", "point") == pytest.approx(expected)


def test_missing_uncontrolled_run_is_said_so(tmp_path, monkeypatch):
    monkeypatch.setattr(target, "OUTPUT", tmp_path)
    with pytest.raises(FileNotFoundError, match="runs.uncontrolled.flight cs1"):
        target.target_apogee("cs1", "point")


def test_fixed_target():
    rule = {"rule": "fixed", "height": 3000.0}
    assert target.target_from_rule(rule, mean=None) == 3000.0


@pytest.mark.parametrize("model", sizing.MODELS)
def test_required_size_reaches_the_target(coast, model):
    drag = drag_model(model, coast)
    goal = drag.apogee(STATE, drag.closed) - 150.0
    scale = drag.required_scale(STATE, goal)
    assert scale > drag.closed
    assert drag.apogee(STATE, scale) == pytest.approx(goal, abs=0.1)
    assert drag.extra_cd(scale, STATE) > 0.0


def test_no_brake_needed_and_unreachable(coast):
    drag = drag_model("split", coast)
    assert drag.required_scale(STATE, 1e5) == 0.0
    assert np.isnan(drag.required_scale(STATE, STATE[0] + 1.0))


def test_area_conversion(coast):
    split = drag_model("split", coast)
    # Split: c_req = K c_b, so A_b = K A.
    c_req = split.extra_cd(0.1, STATE)
    assert sizing.area_cm2(c_req, 0.005, C_B) == pytest.approx(0.1 * 0.005 * 1e4)
    coupled = drag_model("coupled", coast)
    mach = coast.mach(*STATE)
    assert coupled.extra_cd(1.5, STATE) == pytest.approx(0.5 * coast.body(mach))


def test_latest_opening_time_is_interpolated():
    t = np.array([2.0, 3.0, 4.0])
    areas = np.array([5.0, 10.0, 20.0])
    assert sizing.latest_opening(t, areas, 15.0) == pytest.approx(3.5)
    assert sizing.latest_opening(t, areas, 30.0) == 4.0
    assert np.isnan(sizing.latest_opening(t, areas, 4.0))


RULES = {"earliest": "burnout"}


@pytest.fixture(scope="module")
def sized():
    """(scenario, target, M0, the areas of 4 flights)."""
    scenario = load_case("cs1", "point")
    mach_0 = sizing_study.nominal_start(scenario, RULES).mach_0
    goal = 2200.0
    flights = sizing_study.fly_samples(
        scenario, airframe_mass("cs1"), RULES, goal, 4, 30.0, C_B, mach_0
    )
    return scenario, goal, mach_0, flights


@pytest.mark.parametrize("model", sizing.MODELS)
def test_each_flight_is_sized_with_every_model(sized, model):
    """The area that the study gives brings that very flight to the target."""
    scenario, goal, mach_0, flights = sized
    short, _ = monte_carlo.to_apogee(scenario)
    dispersed = add_uncertainties(short, airframe_mass("cs1"))
    burn_time = scenario["motor"]["burn_time"]
    for index, area in enumerate(flights[f"area_{model}_cm2"]):
        coast, state, free = sizing_study.sample_flight(dispersed, index, burn_time, 0.0)
        assert free == flights["apogee_free_m"][index]  # the same flights for every model
        drag = sizing.DragModel(model, coast, mach_0, C_B)
        extra_cd = area * 1e-4 * C_B / coast.area
        if model == "coupled":  # back from the area with the Mach number of this flight
            scale = 1.0 + extra_cd / coast.body(coast.mach(*state))
        else:
            scale = extra_cd / C_B
        assert area > 0.0
        assert drag.apogee(state, scale) == pytest.approx(goal, abs=0.1)


def test_m0_of_the_linearised_model_is_not_that_of_the_flight(sized):
    scenario, goal, mach_0, flights = sized
    other = sizing_study.fly_samples(
        scenario, airframe_mass("cs1"), RULES, goal, 1, 30.0, C_B, mach_0 + 0.2
    )
    assert other["area_linearised_cm2"][0] != flights["area_linearised_cm2"][0]
    for model in ("split", "coupled"):
        assert other[f"area_{model}_cm2"][0] == flights[f"area_{model}_cm2"][0]


def test_unreachable_flights_count_as_infinite():
    needed = np.array([0.0] + [10.0] * 97 + [20.0, np.nan])
    found = sizing_study.area_statistics(needed)
    assert found["share_unreachable"] == 0.01 and found["share_no_brake"] == 0.01
    assert found["area_p95_cm2"] == 10.0
    assert found["area_p99_cm2"] == np.inf
    assert found["area_max_cm2"] == np.inf


def test_earliest_moment():
    states = {"t": np.array([0.0, 2.0, 5.0, 9.0]), "h": np.array([0.0, 300.0, 1600.0, 2500.0])}
    assert opening.first_allowed(states, 2.0, {"earliest": "burnout"}) == 1
    assert opening.first_allowed(states, 2.0, {"min_height": 1500.0}) == 2
    assert opening.first_allowed(states, 2.0, {"min_height": 100.0}) == 1
    assert opening.first_allowed(states, 2.0, {"min_height": 9000.0}) is None
    with pytest.raises(ValueError, match="never reaches"):
        opening.nominal_opening(states, 2.0, {"min_height": 9000.0})
