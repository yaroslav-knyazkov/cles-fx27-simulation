"""Target apogee, required brake size (Algorithm 2) and the area conversion."""

import numpy as np
import pytest

from utils.case import target
from utils.flight.coast import Coast
from utils.case.load_case import load_case
from runs.controller_airbrake import brake_area

STATE = (400.0, 20.0, 220.0)  # about CS1 at burnout: height, horizontal speed, speed up


@pytest.fixture(scope="module")
def coast():
    return Coast(load_case("cs1"))


def write_summary(folder, mean):
    path = folder / "cs1" / "point" / "uncontrolled"
    path.mkdir(parents=True)
    (path / "summary.csv").write_text(f"nominal_apogee_m,mean_m\n1,{mean}\n")


@pytest.mark.parametrize(("mean", "expected"), [(2000.0, 1800.0), (3350.0, 2700.0)])
def test_cspace_target_is_below_the_mean_and_the_ceiling(tmp_path, monkeypatch, mean, expected):
    monkeypatch.setattr(target, "OUTPUT", tmp_path)
    write_summary(tmp_path, mean)
    assert target.target_apogee("cs1", "point") == pytest.approx(expected)


def test_missing_uncontrolled_run_is_said_so(tmp_path, monkeypatch):
    monkeypatch.setattr(target, "OUTPUT", tmp_path)
    with pytest.raises(FileNotFoundError, match="runs.uncontrolled.flight cs1"):
        target.target_apogee("cs1", "point")


def test_fixed_target():
    rule = {"rule": "fixed", "height": 3000.0}
    assert target.target_from_rule(rule, mean=None, ceiling=None) == 3000.0


@pytest.mark.parametrize("model", brake_area.MODELS)
def test_required_size_reaches_the_target(coast, model):
    drag = brake_area.DragModel(model, coast, mach_0=0.65)
    goal = drag.apogee(STATE, drag.closed) - 150.0
    scale = drag.required_scale(STATE, goal)
    assert scale > drag.closed
    assert drag.apogee(STATE, scale) == pytest.approx(goal, abs=0.1)
    assert drag.extra_cd(scale, STATE) > 0.0


def test_no_brake_needed_and_unreachable(coast):
    drag = brake_area.DragModel("split", coast, mach_0=0.65)
    assert drag.required_scale(STATE, 1e5) == 0.0
    assert np.isnan(drag.required_scale(STATE, STATE[0] + 1.0))


def test_area_conversion(coast):
    split = brake_area.DragModel("split", coast, mach_0=0.65)
    # Split: c_req = K c_b, so A_b = K A.
    c_req = split.extra_cd(0.1, STATE)
    assert brake_area.area_cm2(c_req, 0.005) == pytest.approx(0.1 * 0.005 * 1e4)
    coupled = brake_area.DragModel("coupled", coast, mach_0=0.65)
    mach = coast.mach(*STATE)
    assert coupled.extra_cd(1.5, STATE) == pytest.approx(0.5 * coast.body(mach))


def test_latest_opening_time_is_interpolated():
    t = np.array([2.0, 3.0, 4.0])
    areas = np.array([5.0, 10.0, 20.0])
    assert brake_area.latest_opening(t, areas, 15.0) == pytest.approx(3.5)
    assert brake_area.latest_opening(t, areas, 30.0) == 4.0
    assert np.isnan(brake_area.latest_opening(t, areas, 4.0))


def test_earliest_moment():
    states = {"t": np.array([0.0, 2.0, 5.0, 9.0]), "h": np.array([0.0, 300.0, 1600.0, 2500.0])}
    assert brake_area.first_allowed(states, 2.0, {"earliest": "burnout"}) == 1
    assert brake_area.first_allowed(states, 2.0, {"min_height": 1500.0}) == 2
    assert brake_area.first_allowed(states, 2.0, {"min_height": 100.0}) == 1
    assert brake_area.first_allowed(states, 2.0, {"min_height": 9000.0}) is None
