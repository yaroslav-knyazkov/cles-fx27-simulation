"""Uncertainties, speed settings, reproducibility and the ideal-value search (few samples)."""

import numpy as np
import pytest
from rocket_physics import api

from utils.flight import monte_carlo
from utils.uncontrolled import idealize
from utils.case.load_case import airframe_mass, load_case
from utils.case.uncertainty import add_uncertainties
from runs.uncontrolled.motor_sweep import sweep_scenario

MASS = airframe_mass("cs1")


def highest(scenario, airframe, samples):
    result = monte_carlo.run(scenario, airframe, samples, workers=1, max_step=0.1)
    return monte_carlo.apogees(result).max()


def test_uncertainties_give_a_valid_dispersion():
    scenario = load_case("cs1")
    dispersed = add_uncertainties(scenario, MASS)
    validated = api.validate(dispersed)
    validated.dispersion.check(validated.model_dump(mode="json", exclude={"dispersion"}))
    mean, sigma = dispersed["dispersion"]["fields"]["rocket.dry_mass"]["normal"]
    assert mean == scenario["rocket"]["dry_mass"]
    assert sigma == pytest.approx(0.02 * MASS)


def test_wind_around_a_mean_wind_is_refused():
    scenario = load_case("cs1")
    scenario["environment"]["wind"] = {
        "name": "uniform",
        "params": {"speed_m_s": 4.0, "direction_from_deg": 90.0},
    }
    with pytest.raises(NotImplementedError):
        add_uncertainties(scenario, MASS)


@pytest.mark.parametrize(
    ("make", "max_step"),
    [
        (lambda: load_case("cs1"), monte_carlo.MC_MAX_STEP),
        (lambda: sweep_scenario("pro98-19318N3301")[0], monte_carlo.SWEEP_MAX_STEP),  # fastest
    ],
    ids=["cspace", "sweep"],
)
def test_fast_settings_move_the_apogee_by_less_than_1_m(make, max_step):
    scenario = make()
    scenario["environment"]["wind"] = {
        "name": "uniform",
        "params": {"speed_m_s": 5.0, "direction_from_deg": 0.0},
    }
    short, fast = monte_carlo.to_apogee(scenario, max_step)
    short["integration"] = {"max_step": 0.01, "duration": short["integration"]["duration"]}
    exact = api.run_simulation("flight", short)
    assert fast.metrics["apogee_agl"] == pytest.approx(exact.metrics["apogee_agl"], abs=1.0)


def test_monte_carlo_is_reproducible():
    first = monte_carlo.run(load_case("cs1"), MASS, 3, workers=1, max_step=0.1)
    second = monte_carlo.run(load_case("cs1"), MASS, 3, workers=1, max_step=0.1)
    assert not first.failed
    np.testing.assert_array_equal(first.metrics["apogee_agl"], second.metrics["apogee_agl"])


@pytest.mark.parametrize("kind", ["mass", "drag"])
def test_ideal_value_puts_the_highest_apogee_on_the_limit(kind):
    scenario = load_case("cs1")
    limit = highest(scenario, MASS, 2) - 60.0  # reachable with a slightly heavier / draggier one
    solution = idealize.solve(scenario, MASS, kind, limit, samples=2, workers=1, max_step=0.1)
    assert solution["ideal"] > solution["current"]
    candidate, airframe = idealize.with_value(scenario, MASS, kind, solution["ideal"])
    assert highest(candidate, airframe, 2) == pytest.approx(limit, abs=5.0)


def test_unreachable_limit_is_said_so():
    with pytest.raises(idealize.Unreachable):
        idealize.find_root(lambda value: -100.0, current=2.0, lowest=0.1, tolerance=0.001)
