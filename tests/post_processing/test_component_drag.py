"""The drag of each part: it adds up to the build-up and to what the flight used."""

import dataclasses
import math
import sys

import numpy as np
import pytest
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from runs.post_processing import component_drag as component_drag_run
from utils.case.aerodynamics import MACH, openrocket_cx
from utils.case.load_case import airframe_mass, load_case
from utils.case.uncertainty import add_uncertainties
from utils.flight import monte_carlo
from utils.post_processing import component_drag, component_drag_report

CASES = ["cs1", "cs2a", "cs2b"]


def geometry_of(scenario):
    return VehicleGeometry.model_validate(scenario["rocket"]["geometry"])


def flown(scenario):
    short, result = monte_carlo.to_apogee(scenario)
    return short, result, api.flight_history(short, result)


def with_table(scenario, mach, cx):
    scenario["rocket"]["aero"]["params"] = {"mach": list(mach), "cx": list(cx)}
    return scenario


def total_of(parts):
    return np.sum(list(parts.values()), axis=0)


@pytest.mark.parametrize("name", CASES)
def test_parts_sum_to_the_build_up_total(name):
    geometry = geometry_of(load_case(name))
    split = component_drag.part_coefficients(geometry, MACH)
    parts = {part: c["friction"] + c["pressure"] for part, c in split.items()}
    np.testing.assert_allclose(total_of(parts), openrocket_cx(geometry, MACH), rtol=1e-12)


def test_only_present_parts_are_listed():
    assert list(component_drag.part_coefficients(geometry_of(load_case("cs1")), MACH)) == [
        "nose",
        "forward_tube",
        "mid_transition",
        "aft_tube",
        "tail_transition",
        "fins",
        "base",
    ]
    assert list(component_drag.part_coefficients(geometry_of(load_case("cs2a")), MACH)) == [
        "nose",
        "forward_tube",
        "tail_transition",
        "fins",
        "base",
    ]


def test_friction_of_tube_and_fins_by_hand():
    """CS1 at Mach 0.5: fully rough skin friction times each part's own wetted area."""
    mach = 0.5
    length = 0.3 + 0.85 + 0.1 + 0.3357 + 0.0361
    reynolds = 1.225 * mach * 340.294 * length / 1.789e-5
    roughness = 60e-6 / length
    rough = 0.032 * roughness**0.2
    turbulent = 1.0 / (1.5 * math.log(reynolds) - 5.6) ** 2
    assert reynolds > 51.0 * roughness**-1.039  # so the roughness-limited value applies
    c_f = max(rough, turbulent) * (1.0 - 0.1 * mach**2)
    reference = math.pi / 4.0 * 0.08**2
    tube = c_f * (1.0 + 0.08 / (2.0 * length)) * (math.pi * 0.08 * 0.85) / reference
    fins = c_f * (1.0 + 2.0 * 0.0025 / 0.1) * (2 * 3 * 0.1 * 0.08) / reference

    split = component_drag.part_coefficients(geometry_of(load_case("cs1")), np.array([mach]))
    assert split["forward_tube"]["friction"][0] == pytest.approx(tube, rel=1e-9)
    assert split["fins"]["friction"][0] == pytest.approx(fins, rel=1e-9)


@pytest.mark.parametrize("name", CASES)
def test_parts_sum_to_the_flown_drag_up_to_apogee(name):
    scenario, result, history = flown(load_case(name))
    drag = component_drag.flight_drag(scenario, result)
    up = history.t <= result.metrics["apogee_time"]
    np.testing.assert_array_equal(drag["t"], history.t[up])
    np.testing.assert_allclose(total_of(drag["parts"]), history.drag[up], rtol=1e-9, atol=1e-9)
    assert component_drag.UNASSIGNED not in drag["parts"]
    assert drag["factor"] == pytest.approx(1.0)
    for part in drag["friction"]:
        np.testing.assert_allclose(
            drag["friction"][part] + drag["pressure"][part], drag["parts"][part], atol=1e-12
        )


def test_scaled_table_scales_every_part():
    scenario = load_case("cs1")
    params = scenario["rocket"]["aero"]["params"]
    cx = 1.2 * np.array(params["cx"])
    split = component_drag.split_table(geometry_of(scenario), params["mach"], cx)
    assert split["factor"] == pytest.approx(1.2)
    assert component_drag.UNASSIGNED not in split["parts"]
    nose = component_drag.part_coefficients(geometry_of(scenario), MACH)["nose"]
    np.testing.assert_allclose(split["parts"]["nose"], 1.2 * (nose["friction"] + nose["pressure"]))


def test_cfd_table_gives_an_unassigned_part():
    mach = np.array([0.05, 0.3, 0.6, 0.9, 1.2])
    cx = np.array([0.55, 0.52, 0.54, 0.66, 0.80])
    scenario, result, history = flown(with_table(load_case("cs1"), mach, cx))
    drag = component_drag.flight_drag(scenario, result)
    up = history.t <= result.metrics["apogee_time"]
    assert drag["factor"] is None
    assert component_drag.UNASSIGNED in drag["parts"]
    assert np.abs(drag["parts"][component_drag.UNASSIGNED]).max() > 0.1  # N
    np.testing.assert_allclose(total_of(drag["parts"]), history.drag[up], rtol=1e-9, atol=1e-9)


def test_a_cfd_sample_scales_parts_and_unassigned_alike():
    mach = np.array([0.05, 0.3, 0.6, 0.9, 1.2])
    cx = np.array([0.55, 0.52, 0.54, 0.66, 0.80])
    scenario = with_table(load_case("cs1"), mach, cx)
    mass = airframe_mass("cs1")
    study = component_drag.monte_carlo_drag(scenario, mass, samples=1, workers=1)

    short, _ = monte_carlo.to_apogee(scenario)
    sample = api.monte_carlo_sample(add_uncertainties(short, mass), 0).model_dump(mode="json")
    result = api.run_simulation("flight", sample)
    scale = sample["rocket"]["aero"]["params"]["cx"][0] / cx[0]
    assert scale != pytest.approx(1.0)
    history = api.flight_history(sample, result)
    up = history.t <= result.metrics["apogee_time"]
    geometry = geometry_of(scenario)
    nose = component_drag.part_coefficients(geometry, mach)["nose"]
    newtons = history.dynamic_pressure[up] * geometry.reference_area
    newtons = newtons * np.interp(history.mach[up], mach, nose["friction"] + nose["pressure"])
    expected = scale * np.trapezoid(newtons, history.t[up])
    column = study["parts"].index("nose")
    assert study["impulse_Ns"][0, column] == pytest.approx(expected, rel=1e-9)


def test_an_open_air_brake_is_its_own_part(monkeypatch):
    scenario, result, history = flown(load_case("cs1"))
    brake = np.where(history.t > 5.0, 7.0, 0.0)  # N, as if a controller had opened it
    monkeypatch.setattr(
        api, "flight_history", lambda *_: dataclasses.replace(history, actuator_force=brake)
    )
    drag = component_drag.flight_drag(scenario, result)
    up = history.t <= result.metrics["apogee_time"]
    np.testing.assert_array_equal(drag["parts"][component_drag.AIR_BRAKE], brake[up])
    np.testing.assert_allclose(drag["drag"], (history.drag + brake)[up])
    np.testing.assert_allclose(total_of(drag["parts"]), drag["drag"], rtol=1e-9, atol=1e-9)
    assert component_drag.UNASSIGNED not in drag["parts"]


def test_the_ranking_outputs_say_base_drag_is_coasting(monkeypatch, tmp_path):
    rows = [{"part": "base", "gain_minus_10_m": 3.0}]
    assert "coasting" in component_drag_report.ranking_rows(rows)[0]["note"]
    figures = []
    monkeypatch.setattr(
        component_drag_report, "save", lambda figure, *args: figures.append(figure)
    )
    component_drag_report.plot_ranking(tmp_path / "ranking.png", rows, "title")
    assert "coasting" in figures[0].axes[0].get_xlabel()


def test_fewer_than_one_sample_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["component_drag", "cs1", "--samples", "0"])
    with pytest.raises(SystemExit):
        component_drag_run.main()
    assert "--samples must be at least 1" in capsys.readouterr().err


def test_less_drag_on_any_part_raises_the_apogee():
    rows = component_drag.ranking(load_case("cs1"))
    assert len(rows) == 7
    gains = [row["gain_minus_10_m"] for row in rows]
    assert gains == sorted(gains, reverse=True)
    assert all(gain > 0 for gain in gains)
    assert all(row["change_plus_10_m"] < 0 for row in rows)


def test_monte_carlo_flies_the_study_samples():
    scenario = load_case("cs1")
    mass = airframe_mass("cs1")
    study = component_drag.monte_carlo_drag(scenario, mass, samples=2, workers=1)
    reference = monte_carlo.run(scenario, mass, 2, workers=1)
    np.testing.assert_allclose(study["apogee_agl_m"], reference.metrics["apogee_agl"])
    assert study["peak_N"].shape == (2, len(study["parts"]))
    assert study["parts"][-1] == "total"
    for name in ["peak_N", "at_max_q_N", "impulse_Ns"]:
        assert np.all(study[name] >= 0)
    for name in ["at_max_q_N", "impulse_Ns"]:  # peaks of parts need not be simultaneous
        np.testing.assert_allclose(study[name][:, :-1].sum(axis=1), study[name][:, -1])
