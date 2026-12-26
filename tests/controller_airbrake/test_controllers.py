"""Controller A: the laws C1, C2, C3 and the loop around them (Algorithms 3 and 4)."""

import functools
import math

import pytest
from rocket_physics.estimation.vertical import VerticalEstimate

from utils.case.load_case import load_case
from utils.controller_airbrake import closed_loop as run
from utils.controller_airbrake import controllers
from utils.flight.coast import Coast

STATE = (500.0, 25.0, 230.0)  # about CS1 at burnout: height, horizontal speed, speed up
NOMINAL_TOLERANCE = 2.0  # m, how close a nominal flight with ideal sensors must end
CASE = "cs1"
TARGET = 2350.0  # m, about 200 m below the nominal uncontrolled apogee


@functools.cache
def coast():
    return Coast(load_case(CASE))


def vx_of_height(height):
    return 25.0


def build(law, target=TARGET, **options):
    return controllers.LAWS[law](
        coast(), target, vx_of_height, rate_hz=10.0, latency=0.1, start_state=STATE, **options
    )


def estimate(time, height, speed):
    return VerticalEstimate(time, height, speed, 1.0, 1.0)


def apogee_with(opening):
    return coast().apogee(*STATE, command=opening)


@pytest.mark.parametrize("opening", [0, 1])
def test_c1_tables_end_at_the_target(opening):
    # Vertical flight (vx = 0), where the table and a forward flight must agree exactly.
    law = controllers.BoundedTrajectory(
        coast(), TARGET, lambda height: 0.0, rate_hz=10.0, latency=0.1, start_state=STATE
    )
    for height in (500.0, 1500.0, 2200.0):
        speed = law.bounds(height)[opening]
        reached = coast().apogee(height, 0.0, speed, extension=opening, command=opening)
        assert reached == pytest.approx(TARGET, abs=1.0)


def test_c1_interpolates_between_its_bounds():
    law = build("C1")
    slow, fast = law.bounds(STATE[0])
    assert law.law(STATE[0], 25.0, slow - 5.0, 0.0) == 0.0
    assert law.law(STATE[0], 25.0, fast + 5.0, 0.0) == 1.0
    assert law.law(STATE[0], 25.0, 0.5 * (slow + fast), 0.0) == pytest.approx(0.5)


def test_c2_gain_is_the_one_of_the_report():
    law = build("C2")
    assert law.k_p == pytest.approx(1.0 / (apogee_with(0.0) - apogee_with(1.0)))


def test_c3_early_exits_and_bisection():
    calls = []
    law = build("C3")
    predict = law.predict
    law.predict = lambda *arguments: calls.append(1) or predict(*arguments)

    law.target = apogee_with(0.0) + 10.0
    assert law.law(*STATE, 0.0) == 0.0
    assert len(calls) == 1
    calls.clear()
    law.target = apogee_with(1.0) - 10.0
    assert law.law(*STATE, 0.0) == 1.0
    assert len(calls) == 2
    calls.clear()
    law.target = TARGET
    opening = law.law(*STATE, 0.0)
    assert len(calls) == 9  # both ends and N = 7 halvings
    assert law.predict(*STATE, 0.0, opening) == pytest.approx(TARGET, abs=5.0)


@pytest.mark.parametrize("law", ["C1", "C2", "C3"])
def test_faster_rocket_opens_more(law):
    openings = [build(law).law(STATE[0], 25.0, speed, 0.0) for speed in (205.0, 215.0, 225.0)]
    assert openings == sorted(openings)


@pytest.mark.parametrize("law", ["C1", "C2", "C3"])
@pytest.mark.parametrize("bad", [(math.nan, 200.0), (600.0, math.nan), (600.0, math.inf)])
def test_invalid_estimate_opens_fully(law, bad):
    assert build(law)(estimate(3.6, *bad)) == 1.0


def test_brake_stays_closed_below_the_minimum_height():
    law = build("C3", target=1000.0, min_height=1500.0)
    assert law(estimate(3.6, 600.0, 230.0)) == 0.0
    assert law(estimate(8.0, 1600.0, 150.0)) == 1.0


def test_delay_is_propagated_with_the_applied_opening():
    seen = []
    law = build("C3")
    law.law = lambda h, vx, vz, extension: seen.append((h, extension)) or 1.0
    law(estimate(3.6, *STATE[::2]))
    law(estimate(3.7, 520.0, 220.0))
    # The first answer (fully open) is applied from 3.7 s and the brake moves for the 0.1 s delay.
    assert seen[0][1] == 0.0
    assert seen[1][1] == pytest.approx(0.2)
    assert seen[1][0] == pytest.approx(520.0 + 22.0, abs=0.5)


def test_latency_longer_than_the_period_is_refused():
    with pytest.raises(ValueError, match="latency"):
        controllers.LAWS["C3"](
            coast(), TARGET, vx_of_height, rate_hz=10.0, latency=0.2, start_state=STATE
        )


@functools.cache
def setup():
    return run.make_setup(CASE, "ideal", target=TARGET)


@pytest.mark.parametrize("law", ["C1", "C2", "C3"])
def test_nominal_flight_with_ideal_sensors_ends_at_the_target(law):
    flight = run.fly(setup(), law, setup()["scenario"])
    assert flight["apogee_m"] == pytest.approx(TARGET, abs=NOMINAL_TOLERANCE)
    assert flight["petal_movement"] > 0.0


def test_monte_carlo_is_reproducible():
    noisy = run.make_setup(CASE, "default", target=TARGET)
    for sensor in ("accelerometer", "barometer"):  # slower sensors only to keep the test short
        noisy["scenario"]["control"][sensor] = noisy["settings"][sensor] | {"sample_rate_hz": 10.0}
    first = run.fly_sample(noisy, ["C3"], 1)
    second = run.fly_sample(noisy, ["C3"], 1)
    assert first["C3"]["apogee_m"] == second["C3"]["apogee_m"]
    assert first["C3"]["apogee_m"] < first["none"]["apogee_m"]
