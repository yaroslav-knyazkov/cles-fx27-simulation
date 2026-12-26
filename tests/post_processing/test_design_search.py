"""The design search: the baseline is exact, bounds and margin hold, a known optimum is found."""

import argparse

import numpy as np
import pytest
from matplotlib.figure import Figure
from rocket_physics import api

from utils.flight import monte_carlo
from utils.post_processing import cfd_curves, design_search
from utils.case.load_case import load_case, read_toml
from runs.post_processing import design_search as runner


@pytest.fixture(scope="module")
def cs1():
    return load_case("cs1")


@pytest.fixture(scope="module")
def baseline(cs1):
    return design_search.design_values(cs1["rocket"]["geometry"])


def test_zero_change_reproduces_the_baseline_exactly(cs1, baseline):
    same = design_search.design_scenario(cs1, baseline)
    assert same["rocket"] == cs1["rocket"]
    apogee = monte_carlo.to_apogee(cs1)[1].metrics["apogee_agl"]
    assert design_search.apogee(same) == apogee


def test_a_longer_nose_takes_the_fins_with_it(cs1, baseline):
    changed = design_search.with_design(cs1["rocket"]["geometry"], {"nose_length": 0.4})
    assert changed["nose"]["length"] == 0.4
    assert changed["fins"]["station"] == pytest.approx(baseline["nose_length"] - 0.3 + 1.5857)


def test_a_longer_root_chord_keeps_the_trailing_edge(cs1):
    before = cs1["rocket"]["geometry"]["fins"]
    after = design_search.with_design(cs1["rocket"]["geometry"], {"fin_root_chord": 0.13})["fins"]
    assert after["station"] + after["root_chord"] == pytest.approx(
        before["station"] + before["root_chord"]
    )


def test_a_changed_shape_changes_the_reference_length_and_the_table(cs1):
    longer = design_search.design_scenario(cs1, {"nose_length": 0.4})
    assert longer["rocket"]["length"] == pytest.approx(cs1["rocket"]["length"] + 0.1)
    assert longer["rocket"]["aero"] != cs1["rocket"]["aero"]
    assert longer["rocket"]["dry_mass"] == cs1["rocket"]["dry_mass"]


def test_a_rocket_that_flies_a_cfd_table_is_refused(cs1, baseline):
    other = load_case("cs1")
    other["rocket"]["aero"]["params"] = {"mach": [0.1, 1.0], "cx": [0.5, 0.6]}
    with pytest.raises(ValueError, match="build-up"):
        design_search.design_scenario(other, baseline)


def test_bounds_come_from_the_file_and_the_rocket(cs1):
    settings = design_search.load_settings()
    bounds = design_search.resolve_bounds(
        settings, cs1["rocket"]["geometry"], read_toml("motors", "pro54-2060K570")["diameter"]
    )
    assert bounds["tail_aft_diameter"] == (0.054, pytest.approx(0.059))
    assert set(bounds) == set(design_search.VARIABLES)
    assert all(low < high for low, high in bounds.values())
    assert "PROPOSAL" in design_search.BOUNDS_FILE.read_text()


def test_the_search_finds_a_known_optimum():
    def height(v):
        return 100 - (v["a"] - 0.7) ** 2 * 50 - (v["b"] - 3.0) ** 2

    found = design_search.search(
        height, {"a": 0.1, "b": 1.0, "c": 5.0}, {"a": (0.0, 1.0), "b": (0.0, 10.0)}
    )
    assert found.values["a"] == pytest.approx(0.7, abs=0.01)
    assert found.values["b"] == pytest.approx(3.0, abs=0.06)
    assert found.values["c"] == 5.0  # no bounds: not searched
    assert found.height == pytest.approx(100.0, abs=0.01)


def test_the_search_finds_a_kink():
    found = design_search.search(lambda v: -abs(v["a"] - 0.33), {"a": 0.9}, {"a": (0.0, 1.0)})
    assert found.values["a"] == pytest.approx(0.33, abs=0.005)


def test_bounds_are_respected_even_from_a_start_outside():
    seen = []

    def height(v):
        seen.append(v["a"])
        return v["a"]

    found = design_search.search(height, {"a": -5.0}, {"a": (0.2, 0.8)})
    assert found.values["a"] == pytest.approx(0.8)
    assert min(seen) >= 0.2 and max(seen) <= 0.8


def test_the_constraint_holds_and_the_optimum_lies_on_it():
    def height(v):
        return -((v["a"] - 1) ** 2) - (v["b"] - 1) ** 2

    found = design_search.search(
        height,
        {"a": 0.0, "b": 0.0},
        {"a": (0.0, 1.0), "b": (0.0, 1.0)},
        margin=lambda v: 1.0 - v["a"] - v["b"],
    )
    assert found.values["a"] + found.values["b"] <= 1.0 + 1e-9
    assert found.height == pytest.approx(-0.5, abs=0.01)


def test_nothing_feasible_is_said():
    with pytest.raises(ValueError, match="no design"):
        design_search.search(lambda v: 0.0, {"a": 0.5}, {"a": (0.0, 1.0)}, margin=lambda v: -1.0)


def test_sweep_stays_in_the_range_and_marks_what_is_outside_the_bounds():
    rows = design_search.sweep(
        lambda v: v["a"], {"a": 1.0}, {"a": (2.0, 4.0)}, points=5
    )
    assert [r["value"] for r in rows] == [1.0, 2.0, 2.5, 3.0, 3.5, 4.0]
    assert [r["within_bounds"] for r in rows] == [False, True, True, True, True, True]
    assert rows[0]["apogee_change_m"] == 0.0 and rows[-1]["apogee_change_m"] == 3.0


def test_without_a_centre_of_mass_the_fins_stay():
    names = design_search.searchable(design_search.VARIABLES, cg=None)
    assert not [n for n in names if n.startswith("fin_")]
    assert design_search.searchable(design_search.VARIABLES, cg=1.0) == list(
        design_search.VARIABLES
    )


def test_smaller_fins_lose_static_margin(cs1):
    geometry = cs1["rocket"]["geometry"]
    smaller = design_search.with_design(geometry, {"fin_semispan": 0.05})
    assert design_search.static_margin(smaller, geometry, 1.0) < design_search.static_margin(
        geometry, geometry, 1.0
    )


def test_the_centre_of_mass_moves_back_with_a_longer_nose(cs1):
    geometry = cs1["rocket"]["geometry"]
    longer = design_search.with_design(geometry, {"nose_length": 0.4})
    moved = design_search.static_margin(longer, geometry, 1.0)
    held = design_search.static_margin(longer, longer, 1.0)
    assert moved == pytest.approx(held - 0.1 / 0.08)


def test_more_mass_lowers_the_apogee(cs1):
    assert -100.0 < design_search.mass_exchange(cs1, 0.1) < -5.0


def test_every_variable_not_searched_is_listed_with_a_reason():
    bounds = {n: (0.0, 1.0) for n in ("tail_length", "nose_length", "fin_thickness", "fin_semispan")}
    gains = {"tail_length": 0.5, "nose_length": 30.0, "fin_thickness": 7.0, "fin_semispan": 20.0}
    searched, left_out = design_search.select_variables(
        bounds, list(bounds), gains, outside=[], min_gain=2.0, max_variables=2
    )
    assert searched == ["nose_length", "fin_semispan"]
    assert set(left_out) == set(design_search.VARIABLES) - set(searched)
    assert "7.0 m" in left_out["fin_thickness"] and "at most 2" in left_out["fin_thickness"]
    assert "0.5 m" in left_out["tail_length"] and "2 m" in left_out["tail_length"]
    assert "no bounds" in left_out["tail_aft_diameter"]
    _, without_cg = design_search.select_variables(
        bounds, ["tail_length", "nose_length"], gains, outside=[], min_gain=2.0, max_variables=5
    )
    assert "centre of mass" in without_cg["fin_semispan"]


def test_other_settings_get_another_folder(tmp_path):
    a, b = tmp_path / "points.csv", tmp_path / "other" / "points.csv"
    b.parent.mkdir()
    a.write_text("1")
    b.write_text("2")
    default = design_search.BOUNDS_FILE
    names = [
        design_search.run_name(None, None, default),
        design_search.run_name(1.0, None, default),
        design_search.run_name(1.12, None, default),
        design_search.run_name(None, a, default),
        design_search.run_name(None, b, default),
        design_search.run_name(1.0, a, default),
        design_search.run_name(None, None, a),
    ]
    assert names[0] == "design_search"
    assert len(set(names)) == len(names)


@pytest.mark.parametrize(("cg", "cfd"), [(None, None), (1.12, cfd_curves.EXAMPLE_FILE)])
def test_every_output_of_a_search_states_its_conditions(tmp_path, monkeypatch, cg, cfd):
    bounds = tmp_path / "bounds.toml"
    bounds.write_text(
        "[variables]\nnose_length = { lower = 0.25, upper = 0.35 }\n"
        "fin_thickness = { lower = 0.0025, upper = 0.0035 }\n"
        "[constraints]\nmin_static_margin_cal = 0.1\n"
        "[search]\nsweep_points = 2\nmin_gain_m = 1000.0\nmax_variables = 1\nmax_step = 0.05\n"
    )
    folders, figures = [], []

    def folder(case, model, run):
        folders.append(run)
        return tmp_path

    original = Figure.savefig

    def keep(figure, *args, **kwargs):
        figures.append(" ".join(" ".join(t.get_text() for t in figure.texts).split()))
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", keep)
    monkeypatch.setattr(runner, "run_folder", folder)
    # Nothing is worth searching here: the search itself is tested above.
    monkeypatch.setattr(
        design_search, "search", lambda h, start, *a, **k: design_search.Found(start, 0.0, 0)
    )
    arguments = argparse.Namespace(
        cg=cg, cfd=cfd, bounds=bounds, mass_step=0.1, no_mass_rate=True
    )
    runner.study("cs1", arguments)
    assert folders == [design_search.run_name(cg, cfd, bounds)]

    stability = "NOT checked" if cg is None else "CG 1.12 m"
    source = "drag: theory" if cfd is None else f"SYNTHETIC file {cfd.name}"
    expected = ["mass held constant", stability, source, "coasting value", "ceiling 3000 m"]
    files = {f.name for f in tmp_path.glob("*.csv")}
    assert files == {"sweep.csv", "summary.csv", "best.csv", "components.csv", "cx.csv"}
    for name in files:
        lines = (tmp_path / name).read_text().splitlines()
        assert "conditions" in lines[0], name
        for part in expected:
            assert part in lines[1], (name, part)
    assert len(figures) == 2
    for text in figures:
        for part in expected:
            assert part in text, part
    best = (tmp_path / "best.csv").read_text()
    assert "fin_thickness" in best and "left_out_because" in best
    assert "Left out" in (tmp_path / "remarks.txt").read_text()


def test_part_impulses_add_up_to_the_flight_drag(cs1, baseline):
    impulses = design_search.part_impulses(cs1, baseline)
    short, result = monte_carlo.to_apogee(cs1)
    history = api.flight_history(short, result)
    up = history.t <= result.metrics["apogee_time"]
    assert sum(impulses.values()) == pytest.approx(
        np.trapezoid(history.drag[up], history.t[up]), rel=1e-3
    )
