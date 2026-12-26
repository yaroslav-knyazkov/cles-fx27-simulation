"""QA: component drag against hand calculations, scaled samples, and seed reproducibility."""

import copy
import math

import numpy as np
import pytest
from rocket_physics import api

from utils.case.load_case import airframe_mass, load_case
from utils.case.uncertainty import add_uncertainties
from utils.flight import monte_carlo
from utils.post_processing import component_drag
from utils.post_processing.component_drag_report import percentiles

CASES = ["cs1", "cs2a", "cs2b"]


@pytest.mark.parametrize("name", CASES)
def test_base_and_boattail_by_hand(name):
    """Base: the aft disk only. Tail: f(gamma) times base drag on the annulus."""
    geometry, _, _ = component_drag.flown_table(load_case(name))
    tail = geometry.tail_transition
    fore, aft = tail.fore_diameter, tail.aft_diameter
    gamma = tail.length / (fore - aft)
    factor = 1.0 if gamma < 1 else max(0.0, (3.0 - gamma) / 2.0)
    mach = np.array([0.5])
    base = 0.12 + 0.13 * mach**2
    reference = math.pi / 4 * 0.08**2
    split = component_drag.part_coefficients(geometry, mach)
    np.testing.assert_allclose(
        split["base"]["pressure"], base * math.pi / 4 * aft**2 / reference, rtol=1e-12
    )
    np.testing.assert_allclose(
        split["tail_transition"]["pressure"],
        factor * base * math.pi / 4 * (fore**2 - aft**2) / reference,
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("name", CASES)
def test_wetted_areas_add_to_the_library_body_area(name):
    geometry, _, _ = component_drag.flown_table(load_case(name))
    areas = component_drag.wetted_areas(geometry)
    fins = areas.pop("fins")
    assert sum(areas.values()) == pytest.approx(geometry.wetted_area_body, rel=1e-12)
    assert fins == pytest.approx(geometry.wetted_area_fins)


@pytest.mark.parametrize("name", CASES)
def test_parts_sum_to_the_flown_drag_of_a_dispersed_sample(name):
    scenario = load_case(name)
    short, _ = monte_carlo.to_apogee(scenario)
    dispersed = add_uncertainties(short, airframe_mass(name))
    sample = api.monte_carlo_sample(dispersed, 1).model_dump(mode="json")
    result = api.run_simulation("flight", sample)
    drag = component_drag.flight_drag(sample, result)
    ratio = np.array(sample["rocket"]["aero"]["params"]["cx"]) / np.array(
        scenario["rocket"]["aero"]["params"]["cx"]
    )
    assert drag["factor"] == pytest.approx(ratio[0])
    assert drag["factor"] != pytest.approx(1.0)
    assert component_drag.UNASSIGNED not in drag["parts"]
    total = np.sum(list(drag["parts"].values()), axis=0)
    np.testing.assert_allclose(total, drag["drag"], rtol=1e-9, atol=1e-9)


def test_monte_carlo_is_reproducible_and_follows_the_seed():
    scenario = load_case("cs1")
    mass = airframe_mass("cs1")
    first = component_drag.monte_carlo_drag(scenario, mass, samples=2, workers=1)
    again = component_drag.monte_carlo_drag(copy.deepcopy(scenario), mass, samples=2, workers=1)
    for key in ["apogee_agl_m", "peak_N", "at_max_q_N", "impulse_Ns"]:
        np.testing.assert_array_equal(first[key], again[key])
    scenario["seed"] += 1
    other = component_drag.monte_carlo_drag(scenario, mass, samples=2, workers=1)
    assert not np.allclose(first["apogee_agl_m"], other["apogee_agl_m"])


def test_a_failed_sample_is_listed_and_left_out_of_the_percentiles(monkeypatch):
    original = api.monte_carlo_sample

    def failing(config, index):
        if index == 1:
            raise RuntimeError("boom")
        return original(config, index)

    monkeypatch.setattr(api, "monte_carlo_sample", failing)
    study = component_drag.monte_carlo_drag(
        load_case("cs1"), airframe_mass("cs1"), samples=3, workers=1
    )
    assert study["failed"] == [(1, "RuntimeError: boom")]
    assert np.isnan(study["impulse_Ns"][1]).all()
    np.testing.assert_allclose(
        percentiles(study, "impulse_Ns"),
        np.percentile(study["impulse_Ns"][[0, 2]], [5, 50, 95], axis=0),
    )
