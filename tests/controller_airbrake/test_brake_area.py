"""Target apogee, required brake size (Algorithm 2) and the area conversion."""

import numpy as np
import pytest

from utils.case import target
from utils.case.load_case import load_case, read_toml
from utils.controller_airbrake import sizing
from utils.flight import opening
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


def test_earliest_moment():
    states = {"t": np.array([0.0, 2.0, 5.0, 9.0]), "h": np.array([0.0, 300.0, 1600.0, 2500.0])}
    assert opening.first_allowed(states, 2.0, {"earliest": "burnout"}) == 1
    assert opening.first_allowed(states, 2.0, {"min_height": 1500.0}) == 2
    assert opening.first_allowed(states, 2.0, {"min_height": 100.0}) == 1
    assert opening.first_allowed(states, 2.0, {"min_height": 9000.0}) is None
    with pytest.raises(ValueError, match="never reaches"):
        opening.nominal_opening(states, 2.0, {"min_height": 9000.0})
