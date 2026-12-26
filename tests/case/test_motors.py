"""Every motor config points at a curve that matches its rated impulse."""

import numpy as np
import pytest

from utils.case.load_case import read_thrust_curve, read_toml
from utils.paths import CONFIG, ROOT

MOTORS = sorted(path.stem for path in (CONFIG / "motors").glob("*.toml"))


def test_all_motors_are_there():
    assert len(MOTORS) == 29


@pytest.mark.parametrize("name", MOTORS)
def test_curve_matches_rating(name):
    motor = read_toml("motors", name)
    t, force = read_thrust_curve(ROOT / motor["curve"])
    assert np.trapezoid(force, t) == pytest.approx(motor["impulse"], rel=0.05)
    assert motor["burn_time"] == t[-1]
    assert motor["designation"] == name.split("-")[1]
    assert motor["diameter"] * 1000 == pytest.approx(int(name.split("-")[0].removeprefix("pro")))
