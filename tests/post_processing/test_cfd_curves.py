"""CFD points correct the theoretical c(M): exact where they can be, flagged where they cannot."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.aerodynamics import openrocket_cx, read_cfd
from utils.case.load_case import load_case
from utils.flight import monte_carlo
from utils.post_processing import cfd_curves, cfd_methods, cfd_report, cfd_study
from utils.post_processing.conditions import conditions

POINTS = np.array([0.3, 0.6, 0.9])
GRID = np.linspace(0.05, 1.5, 146)


@pytest.fixture(scope="module")
def geometry():
    return VehicleGeometry.model_validate(load_case("cs1")["rocket"]["geometry"])


def points_of(geometry, parts: dict, mach=POINTS):
    """CfdPoints from {part: function(theory values, mach) -> cfd values}."""
    theory = cfd_curves.theory_parts(geometry, mach)
    theory["total"] = openrocket_cx(geometry, mach)
    return cfd_curves.CfdPoints(
        reference_area=geometry.reference_area,
        parts={name: (mach, change(theory[name], mach)) for name, change in parts.items()},
    )


def write(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


HEADER = ["# reference_area_m2 = 0.005", "part,mach,alpha_deg,cx"]


def test_read_points_sorts_by_mach_and_keeps_the_area(tmp_path):
    file = write(tmp_path / "p.csv", [*HEADER, "total,0.9,0,0.6", "total,0.3,0,0.5"])
    points = cfd_curves.read_points(file)
    assert points.reference_area == 0.005
    np.testing.assert_array_equal(points.parts["total"][0], [0.3, 0.9])
    np.testing.assert_array_equal(points.parts["total"][1], [0.5, 0.6])


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (["part,mach,alpha_deg,cx", "total,0.3,0,0.5"], "reference_area_m2"),
        ([HEADER[0], "part,mach,cx", "total,0.3,0.5"], "part,mach,alpha_deg,cx"),
        ([*HEADER, "wing,0.3,0,0.5"], "wing"),
        ([*HEADER, "total,0.3,0,0.5", "total,0.3,0,0.6"], "twice"),
        (HEADER, "no points"),
    ],
)
def test_bad_files_are_refused(tmp_path, lines, message):
    with pytest.raises(ValueError, match=message):
        cfd_curves.read_points(write(tmp_path / "p.csv", lines))


def test_angle_of_attack_is_refused_for_now(tmp_path):
    file = write(tmp_path / "p.csv", [*HEADER, "total,0.3,4,0.5"])
    with pytest.raises(NotImplementedError, match="angle of attack"):
        cfd_curves.read_points(file)


def test_a_constant_factor_is_recovered_everywhere(geometry):
    points = points_of(geometry, {"total": lambda c, m: 1.2 * c})
    curves = cfd_curves.curves(geometry, cfd_curves.fit(points, geometry), GRID)
    np.testing.assert_allclose(curves.cx, 1.2 * openrocket_cx(geometry, GRID), rtol=1e-12)


def test_a_linear_ratio_is_recovered_inside_the_points_and_held_outside(geometry):
    points = points_of(geometry, {"total": lambda c, m: c * (0.9 + 0.3 * m)})
    curves = cfd_curves.curves(geometry, cfd_curves.fit(points, geometry), GRID)
    ratio = curves.cx / openrocket_cx(geometry, GRID)
    np.testing.assert_allclose(ratio, 0.9 + 0.3 * np.clip(GRID, 0.3, 0.9), rtol=1e-12)


def test_extrapolation_is_masked_and_given_as_ranges(geometry):
    correction = cfd_curves.fit(points_of(geometry, {"total": lambda c, m: c}), geometry)
    curves = cfd_curves.curves(geometry, correction, GRID)
    outside = (GRID < 0.3 - 1e-9) | (GRID > 0.9 + 1e-9)
    np.testing.assert_array_equal(curves.extrapolated, outside)
    assert correction.extrapolated_ranges(0.05, 1.5) == [(0.05, 0.3), (0.9, 1.5)]
    assert correction.extrapolated_ranges(0.4, 0.8) == []


def test_a_flight_that_leaves_the_cfd_range_is_reported(geometry):
    correction = cfd_curves.fit(points_of(geometry, {"total": lambda c, m: c}), geometry)
    t = np.linspace(0.0, 4.0, 5)
    report = cfd_curves.flight_extrapolation(correction, t, np.array([0.1, 0.5, 0.95, 0.5, 0.1]))
    assert report["mach_max"] == 0.95
    assert report["time_share"] == pytest.approx(0.5)  # half of the trapezoidal time
    assert report["ranges"] == [(0.1, 0.3), (0.9, 0.95)]


def test_one_part_corrected_leaves_the_others_at_theory(geometry):
    points = points_of(geometry, {"base": lambda c, m: 1.5 * c})
    curves = cfd_curves.curves(geometry, cfd_curves.fit(points, geometry), GRID)
    theory = cfd_curves.theory_parts(geometry, GRID)
    np.testing.assert_allclose(curves.parts["base"], 1.5 * theory["base"], rtol=1e-12)
    np.testing.assert_allclose(curves.parts["fins"], theory["fins"], rtol=1e-12)
    np.testing.assert_allclose(curves.cx, sum(curves.parts.values()), rtol=1e-12)


def test_the_total_fixes_what_the_listed_parts_leave_over(geometry):
    points = points_of(geometry, {"base": lambda c, m: 1.5 * c, "total": lambda c, m: 1.2 * c})
    curves = cfd_curves.curves(geometry, cfd_curves.fit(points, geometry), POINTS)
    np.testing.assert_allclose(curves.cx, 1.2 * openrocket_cx(geometry, POINTS), rtol=1e-12)
    np.testing.assert_allclose(
        curves.parts["base"], 1.5 * cfd_curves.theory_parts(geometry, POINTS)["base"], rtol=1e-12
    )


def test_a_near_zero_part_is_corrected_by_a_difference_not_a_ratio(geometry):
    theory = {"tiny": np.array([1e-6, 1e-6, 0.05]), "other": np.array([0.4, 0.4, 0.4])}
    mach = POINTS
    cfd = cfd_curves.CfdPoints(1.0, {"tiny": (mach, np.array([0.004, 0.004, 0.054]))})
    group = cfd_curves.fit_parts(cfd.parts, theory_at=lambda name, m: theory[name])[0]
    assert group.kind == "additive"
    np.testing.assert_allclose(group.values, [0.004 - 1e-6, 0.004 - 1e-6, 0.004])


def test_a_difference_never_makes_a_part_negative():
    correction = cfd_curves.Correction(
        (cfd_curves.Group(("tiny",), POINTS, "additive", np.full(3, -0.01)),)
    )
    corrected = correction.apply({"tiny": np.array([0.0, 0.02, 0.005])}, POINTS)
    np.testing.assert_allclose(corrected["tiny"], [0.0, 0.01, 0.0])


def test_a_part_the_rocket_has_not_is_refused(geometry):
    cfd = cfd_curves.CfdPoints(1.0, {"launch_lug": (POINTS, np.full(3, 0.1))})
    with pytest.raises(ValueError, match="launch_lug"):
        cfd_curves.fit(cfd, geometry)


def test_another_reference_area_is_converted(geometry):
    cx = 1.2 * openrocket_cx(geometry, POINTS)
    cfd = cfd_curves.CfdPoints(2 * geometry.reference_area, {"total": (POINTS, cx / 2)})
    curves = cfd_curves.curves(geometry, cfd_curves.fit(cfd, geometry), POINTS)
    np.testing.assert_allclose(curves.cx, cx, rtol=1e-12)


def test_a_case_flies_with_the_corrected_table(geometry):
    scenario = load_case("cs1")
    correction = cfd_curves.fit(points_of(geometry, {"total": lambda c, m: 1.2 * c}), geometry)
    curves = cfd_curves.curves(geometry, correction)
    flown = cfd_curves.fly_with(scenario, curves)
    assert flown["rocket"]["aero"]["name"] == "tabulated"
    assert scenario["rocket"]["aero"]["params"]["cx"] != flown["rocket"]["aero"]["params"]["cx"]
    short, result = monte_carlo.to_apogee(flown)
    assert result.metrics["apogee_agl"] < monte_carlo.to_apogee(scenario)[1].metrics["apogee_agl"]
    assert api.flight_history(short, result).mach.max() > 0.3


def test_the_example_file_is_marked_synthetic_and_reads():
    text = cfd_curves.EXAMPLE_FILE.read_text()
    assert "SYNTHETIC" in text.splitlines()[0]
    assert "total" in cfd_curves.read_points(cfd_curves.EXAMPLE_FILE).parts


def test_the_ratio_is_exact_where_it_should_be_and_the_others_are_not(geometry):
    theory = lambda mach: openrocket_cx(geometry, mach)  # noqa: E731
    rows = cfd_methods.compare_methods(theory, POINTS, GRID[GRID <= 1.2])
    error = {(r["truth"], r["method"]): r["max_error_percent_inside"] for r in rows}
    assert error["level_factor", "ratio"] < 1e-9
    assert error["level_offset", "additive"] < 1e-9
    assert error["level_factor", "linear"] > 0.1


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("base,0.3,0,-0.02", "positive"),
        ("base,0.3,0,0", "positive"),
        ("total,0.3,0,inf", "positive"),
        ("total,0.3,0,nan", "positive"),
        ("total,inf,0,0.5", "mach"),
        ("total,nan,0,0.5", "mach"),
        ("total,-0.3,0,0.5", "mach"),
    ],
)
def test_impossible_values_are_refused_in_a_file(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        cfd_curves.read_points(write(tmp_path / "p.csv", [*HEADER, row]))


@pytest.mark.parametrize("area", ["inf", "nan", "-1"])
def test_an_impossible_reference_area_is_refused(tmp_path, area):
    lines = [f"# reference_area_m2 = {area}", HEADER[1], "total,0.3,0,0.5"]
    with pytest.raises(ValueError, match="reference_area_m2"):
        cfd_curves.read_points(write(tmp_path / "p.csv", lines))


@pytest.mark.parametrize(
    ("part", "cx", "message"),
    [("total", 45.0, "too large"), ("total", -0.4, "positive"), ("base", np.inf, "positive")],
)
def test_impossible_values_are_refused_when_fitting(geometry, part, cx, message):
    points = cfd_curves.CfdPoints(geometry.reference_area, {part: (POINTS, np.full(3, cx))})
    with pytest.raises(ValueError, match=message):
        cfd_curves.fit(points, geometry)


@pytest.mark.parametrize("threshold", [cfd_curves.RATIO_FLOOR, cfd_curves.RATIO_FLOOR / 2])
def test_the_correction_does_not_jump_with_the_theory_value(threshold):
    """Two rockets whose small part differs by 0.1 % must get almost the same curve."""
    curves = []
    for low in (0.999 * threshold, 1.001 * threshold):
        theory = np.array([low, low, low])
        points = {"tiny": (POINTS, np.full(3, 0.03))}
        group = cfd_curves.fit_parts(points, theory_at=lambda name, m, t=theory: t)[0]
        away = {"tiny": np.array([low, 0.05, 2 * low])}  # where the theory has risen
        curves.append(cfd_curves.Correction((group,)).apply(away, POINTS)["tiny"])
    np.testing.assert_allclose(curves[0], curves[1], rtol=0.02)


def test_a_synthetic_file_is_known_as_one(tmp_path):
    assert cfd_curves.read_points(cfd_curves.EXAMPLE_FILE).synthetic
    real = write(tmp_path / "wind_tunnel.csv", [*HEADER, "total,0.3,0,0.5"])
    assert not cfd_curves.read_points(real).synthetic


def test_the_conditions_say_what_a_result_rests_on():
    plain = conditions()
    for part in ("mass held constant", "stability NOT checked", "drag: theory", "coasting value"):
        assert part in plain
    assert "ceiling" not in plain
    text = conditions(
        cg=1.12, min_margin=1.5, source=Path("x_SYNTHETIC.csv"), synthetic=True, ceiling=3000.0
    )
    assert "CG 1.12 m" in text and "NOT checked" not in text
    assert "SYNTHETIC file x_SYNTHETIC.csv" in text and "ceiling 3000 m" in text
    real = conditions(source=Path("run7.csv"))
    assert "CFD file run7.csv" in real and "SYNTHETIC" not in real
    assert "," not in text  # it goes into CSV cells and comment lines


def test_a_marked_table_is_still_read_as_an_aero_file(tmp_path, geometry):
    table = cfd_curves.curves(geometry, None)
    cfd_curves.write_mach_cx(tmp_path / "t.csv", table, conditions())
    assert "mass held constant" in (tmp_path / "t.csv").read_text()
    mach, cx = read_cfd(tmp_path / "t.csv")
    np.testing.assert_allclose(mach, table.mach)
    np.testing.assert_allclose(cx, table.cx, rtol=1e-7)


def test_the_truths_include_shapes_not_made_from_the_theory():
    own = {"bucket_rise08", "falling_then_rise", "early_rise07", "gentle"}
    assert own <= set(cfd_methods.SYNTHETIC_TRUTHS)
    for name in own:
        truth = cfd_methods.SYNTHETIC_TRUTHS[name]
        np.testing.assert_array_equal(truth(lambda m: 0 * m, POINTS), truth(np.sin, POINTS))


def test_mach_sets_are_ranked_by_the_worst_apogee_error_over_truths_and_cases():
    nodes = np.arange(0.0, 1.01, 0.1)
    sensitivities = {
        "a": cfd_methods.Sensitivity(nodes, np.full(nodes.shape, -10.0)),
        "b": cfd_methods.Sensitivity(nodes, np.full(nodes.shape, -40.0)),
    }
    theory = lambda m: 0.4 + 0.1 * np.asarray(m) ** 2  # noqa: E731
    candidates = np.array([0.2, 0.5, 0.8, 1.0])
    rows = cfd_methods.rank_mach_sets(sensitivities, {"a": theory, "b": theory}, candidates, 3)
    assert len(rows) == 4
    assert [r["worst_m"] for r in rows] == sorted(r["worst_m"] for r in rows)
    first = rows[0]
    assert first["worst_m"] == max(first["case_worst_m"].values())
    # One choice checked against the slow way.
    points = np.array(first["mach"])
    slow = []
    for name, sensitivity in sensitivities.items():
        for truth in cfd_methods.SYNTHETIC_TRUTHS.values():

            def difference(m, truth=truth):
                m = np.maximum(m, 0.05)
                drawn = cfd_methods.reconstruct("ratio", points, truth(theory, points), theory, m)
                return drawn - truth(theory, m)

            slow.append(abs(sensitivity.apogee_change(difference)))
    assert first["worst_m"] == pytest.approx(max(slow))


def studied_cs1(folder):
    scenario = load_case("cs1")
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    return cfd_study.Studied(
        "cs1",
        folder,
        scenario,
        lambda mach: openrocket_cx(geometry, np.asarray(mach, dtype=float)),
        ceiling=3000.0,
    )


def test_every_output_of_a_file_run_states_its_conditions(tmp_path, monkeypatch):
    figures = []
    original = Figure.savefig

    def keep(figure, *args, **kwargs):
        figures.append(" ".join(t.get_text() for t in figure.texts))
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", keep)
    cfd_report.curves_from_file(cfd_curves.EXAMPLE_FILE, studied_cs1(tmp_path))
    files = sorted(tmp_path.glob("*.csv"))
    assert {f.name for f in files} == {"curves.csv", "cfd_mach_cx.csv", "flight.csv"}
    for file in files:
        text = file.read_text()
        for part in ("mass held constant", "NOT checked", "SYNTHETIC file", "ceiling 3000 m"):
            assert part in text, (file.name, part)
    assert len(figures) == 1 and "SYNTHETIC file" in " ".join(figures[0].split())


def test_every_output_of_the_study_states_its_conditions(tmp_path, monkeypatch):
    figures = []
    original = Figure.savefig

    def keep(figure, *args, **kwargs):
        figures.append(" ".join(" ".join(t.get_text() for t in figure.texts).split()))
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", keep)
    nodes = np.arange(0.0, 1.01, 0.1)
    sensitivity = cfd_methods.Sensitivity(nodes, np.full(nodes.shape, -10.0))
    monkeypatch.setattr(cfd_study, "CANDIDATES", np.array([0.3, 0.5, 0.6, 0.75, 0.85, 0.9]))
    monkeypatch.setattr(cfd_study, "flown_errors", lambda *args: {"gentle": 1.0})
    studied = studied_cs1(tmp_path)
    methods = cfd_study.compare_methods(studied, sensitivity)
    cfd_report.write_methods(studied, methods, sensitivity)
    cfd_report.write_choice(cfd_study.MachChoice([studied], {"cs1": sensitivity}))
    files = sorted(tmp_path.glob("*.csv"))
    assert {f.name for f in files} >= {"methods.csv", "mach_choice.csv", "mach_choice_flown.csv"}
    for file in files:
        lines = file.read_text().splitlines()
        assert "conditions" in lines[0].split(","), file.name
        assert "mass held constant" in lines[1] and "ceiling 3000 m" in lines[1], file.name
    assert figures and all("invented" in text for text in figures)


def test_apogee_error_estimate_matches_a_flown_one():
    scenario = load_case("cs1")
    sensitivity = cfd_methods.apogee_sensitivity(scenario, spacing=0.1)
    params = scenario["rocket"]["aero"]["params"]
    mach, cx = np.array(params["mach"]), np.array(params["cx"])
    changed = cfd_curves.fly_with(scenario, cfd_curves.Curves(mach, {}, 1.05 * cx, mach < 0))
    nominal = monte_carlo.to_apogee(scenario)[1].metrics["apogee_agl"]
    flown = monte_carlo.to_apogee(changed)[1].metrics["apogee_agl"] - nominal
    estimate = sensitivity.apogee_change(lambda m: 0.05 * np.interp(m, mach, cx))
    assert estimate == pytest.approx(flown, rel=0.05)
