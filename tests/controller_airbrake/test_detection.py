"""Detection of lift-off and burnout, and the flights of part 5 of the report."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from utils.case.load_case import read_toml
from utils.controller_airbrake.closed_loop import draw_sample, make_setup
from utils.controller_airbrake.detection import Detector
from utils.report import variants

SETTINGS = read_toml("controllers", "default")["detection"]


def feed(readings, speed=50.0, step=0.02, **changes):
    """A detector after readings (m/s^2) every `step` seconds."""
    detector = Detector(4.0, 90.0, **(SETTINGS | changes))
    for i, reading in enumerate(readings):
        detector(i * step, reading, SimpleNamespace(speed=speed))
    return detector


def test_gravity_is_taken_off_the_reading():
    # 25 m/s^2 on the accelerometer is an acceleration of 15.2 m/s^2 on a vertical rail
    assert feed([25.0] * 5).liftoff is None
    assert feed([25.0] * 5, remove_gravity=False).liftoff == 0.0


def test_liftoff_needs_speed_too_and_starts_the_timer():
    assert feed([60.0] * 5, speed=4.0).liftoff is None
    detector = feed([9.8] * 5 + [60.0] * 5)
    assert detector.liftoff == pytest.approx(0.1)
    assert detector.timer == pytest.approx(0.1 + 1.1 * 4.0)


def test_burnout_must_hold():
    short = [60.0] * 5 + [-20.0] * 5 + [60.0] * 5
    assert feed(short).burnout is None
    detector = feed(short + [-20.0] * 20)
    assert detector.burnout == pytest.approx(15 * 0.02 + 0.2)


def test_no_burnout_before_liftoff():
    detector = feed([-20.0] * 50)
    assert detector.liftoff is None and detector.burnout is None and detector.timer is None


@pytest.fixture(scope="module")
def setup():
    return make_setup("cs1", "default", model="point", airbrake="one_set")


def test_detected_times_of_a_flight(setup):
    found = variants.detect(setup, draw_sample(setup, 0))
    assert 0.0 < found["liftoff"] - found["true_liftoff"] < 0.3
    assert abs(found["acceleration"] - found["true_burnout"]) < 0.3
    assert found["timer"] > found["true_burnout"]


def test_longer_burn_keeps_the_impulse(setup):
    longer = variants.with_burn_time(setup["scenario"], 1.1)["motor"]
    motor = setup["scenario"]["motor"]

    def impulse(motor):
        return np.trapezoid(motor["thrust_curve"]["F"], motor["thrust_curve"]["t"])

    assert longer["burn_time"] == pytest.approx(1.1 * motor["burn_time"])
    assert impulse(longer) == pytest.approx(impulse(motor))


def test_faults_do_what_they_say(setup):
    sample = draw_sample(setup, 0)

    def error(**variant):
        return variants.fly_variant(setup, "C3", sample, variant)["error_m"]

    plain, closed, open_ = error(), error(blocked=0.0), error(blocked=1.0)
    assert open_ < plain < closed
    assert error(lost={"accelerometer": 0.0}, valid={"sensors_needed": 2}) < plain - 50.0
    assert error() == plain  # nothing is left behind in the setup


def test_one_lost_sensor_is_not_the_end(setup):
    row = variants.fly_variant(setup, "C3", draw_sample(setup, 0), {"lost": {"accelerometer": 0.0}})
    assert row["invalid_calls"] == 0
    assert row["speed_error_rms"] < 5.0  # the barometer alone can follow the flight


def test_without_sensors_the_petals_go_to_the_fail_safe_opening(setup):
    sample = draw_sample(setup, 0)
    both = {"barometer": 0.0, "accelerometer": 0.0}

    def flown(**variant):
        return variants.fly_variant(setup, "C3", sample, variant)

    lost, blocked = flown(lost=both, fail_safe=1.0), flown(blocked=1.0)
    assert lost["invalid_calls"] > 10
    # The same but for the time the petals need to open: they stay open up to the apogee.
    assert blocked["error_m"] < lost["error_m"] < blocked["error_m"] + 150.0
    closed = flown(lost=both, fail_safe=0.0)["error_m"]
    assert lost["error_m"] < closed <= flown(blocked=0.0)["error_m"] + 1e-6


def test_never_detected_means_never_opened(setup):
    sample = draw_sample(setup, 0)
    never = {"start": "acceleration", "detection": {"burnout_acceleration": -1e9}}
    row = variants.fly_variant(setup, "C3", sample, never)
    assert math.isnan(row["acceleration_s"])
    assert row["error_m"] == pytest.approx(
        variants.fly_variant(setup, "C3", sample, {"blocked": 0.0})["error_m"], abs=0.01
    )
