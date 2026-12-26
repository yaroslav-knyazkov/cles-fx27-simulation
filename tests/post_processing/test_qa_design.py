"""QA checks of the CFD correction and the design search, made independently of their authors."""

import copy

import numpy as np
import pytest
from rocket_physics.config.geometry import VehicleGeometry

from utils.flight import monte_carlo
from utils.post_processing import cfd_curves, design_search
from utils.case.aerodynamics import MACH, openrocket_cx
from utils.case.load_case import load_case

POINTS = np.array([0.3, 0.6, 0.9])


@pytest.fixture(scope="module")
def cs1():
    return load_case("cs1")


@pytest.fixture(scope="module")
def geometry(cs1):
    return VehicleGeometry.model_validate(cs1["rocket"]["geometry"])


def fit_total(geometry, cx, area=None):
    area = area or geometry.reference_area
    cfd = cfd_curves.CfdPoints(area, {"total": (POINTS, np.asarray(cx))})
    return cfd_curves.fit(cfd, geometry)


def test_the_curve_matches_a_hand_computation(geometry):
    cfd = np.array([0.45, 0.47, 0.62])
    r = cfd / openrocket_cx(geometry, POINTS)
    mach = np.array([0.1, 0.3, 0.45, 0.6, 0.75, 0.9, 0.95, 1.2])
    ratio = [r[0], r[0], (r[0] + r[1]) / 2, r[1], (r[1] + r[2]) / 2, r[2], r[2], r[2]]
    curves = cfd_curves.curves(geometry, fit_total(geometry, cfd), mach)
    np.testing.assert_allclose(curves.cx, ratio * openrocket_cx(geometry, mach), rtol=1e-12)
    assert curves.extrapolated.tolist() == [True] + [False] * 5 + [True] * 2


@pytest.mark.parametrize(
    ("tail_length", "aft_diameter", "nose_length"),
    [(0.018012, 0.054, 0.2), (0.062456, 0.059182, 0.45)],
)
def test_a_changed_shape_is_the_one_built_by_hand(cs1, tail_length, aft_diameter, nose_length):
    by_hand = copy.deepcopy(cs1["rocket"]["geometry"])
    by_hand["fins"]["station"] += nose_length - by_hand["nose"]["length"]
    by_hand["nose"]["length"] = nose_length
    by_hand["tail_transition"].update(length=tail_length, aft_diameter=aft_diameter)
    shape = VehicleGeometry.model_validate(by_hand)
    changed = design_search.design_scenario(
        cs1,
        {
            "tail_length": tail_length,
            "tail_aft_diameter": aft_diameter,
            "nose_length": nose_length,
        },
    )["rocket"]
    assert changed["geometry"] == by_hand
    assert changed["length"] == shape.total_length
    assert changed["reference_area"] == shape.reference_area
    assert changed["aero"]["params"]["cx"] == openrocket_cx(shape, MACH).tolist()


def test_more_mass_costs_height_and_less_mass_gains_it(cs1):
    lighter = copy.deepcopy(cs1)
    lighter["rocket"]["dry_mass"] -= 0.1
    gained = design_search.apogee(lighter) - design_search.apogee(cs1)
    lost = design_search.mass_exchange(cs1, 0.1)
    assert lost < 0 < gained
    assert gained == pytest.approx(-lost, rel=0.05)


def test_the_centre_of_pressure_matches_a_barrowman_sum(cs1):
    g = cs1["rocket"]["geometry"]
    d = g["forward_tube"]["diameter"]
    terms = [(2.0, 0.5 * g["nose"]["length"])]
    x = g["nose"]["length"] + g["forward_tube"]["length"]
    for name in ["mid_transition", "aft_tube", "tail_transition"]:
        part = g[name]
        if "aft_diameter" in part:
            fore, aft = part["fore_diameter"], part["aft_diameter"]
            ratio = fore / aft
            lift = 2 * ((aft / d) ** 2 - (fore / d) ** 2)
            terms.append((lift, x + part["length"] / 3 * (1 + (1 - ratio) / (1 - ratio**2))))
        x += part["length"]
    fins = g["fins"]
    s, cr, ct = fins["semispan"], fins["root_chord"], fins["tip_chord"]
    sweep, radius = fins["sweep_length"], g["aft_tube"]["diameter"] / 2
    mid_chord = np.hypot(s, sweep + (ct - cr) / 2)
    lift = (1 + radius / (s + radius)) * 4 * fins["count"] * (s / d) ** 2
    lift /= 1 + np.sqrt(1 + (2 * mid_chord / (cr + ct)) ** 2)
    place = fins["station"] + sweep / 3 * (cr + 2 * ct) / (cr + ct)
    place += (cr + ct - cr * ct / (cr + ct)) / 6
    terms.append((lift, place))
    x_cp = sum(c * p for c, p in terms) / sum(c for c, _ in terms)
    assert design_search.centre_of_pressure(g) == pytest.approx(x_cp, abs=0.002)
    assert design_search.static_margin(g, g, 1.0) == pytest.approx((x_cp - 1.0) / d, abs=0.03)


def test_the_case_still_flies_with_its_air_brake_closed(cs1):
    without = copy.deepcopy(cs1)
    without.pop("airbrake", None)
    with_brake = monte_carlo.to_apogee(cs1)[1].metrics["apogee_agl"]
    assert with_brake == pytest.approx(monte_carlo.to_apogee(without)[1].metrics["apogee_agl"])


def test_a_negative_cfd_drag_is_not_turned_into_a_curve(geometry):
    cfd = cfd_curves.CfdPoints(
        geometry.reference_area,
        {"base": (POINTS, np.array([-0.02, 0.05, 0.08]))},
    )
    with pytest.raises(ValueError):
        cfd_curves.fit(cfd, geometry)
