"""Fin sizing: mass model, criterion, damping and flutter formulas, planar check, CFD file."""

import copy
import math

import numpy as np
import pytest
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.load_case import load_case, read_toml
from utils.post_processing import (
    design_search,
    fin_cfd,
    fin_flight,
    fin_mass,
    fin_models,
    fin_report,
    fin_search,
    fin_settings,
)

SETTINGS = fin_settings.load_settings()
LIMITS = SETTINGS["criterion"]
DENSITY = SETTINGS["material"]["density"]


@pytest.fixture(scope="module")
def cs1():
    return load_case("cs1")


@pytest.fixture(scope="module")
def model():
    return fin_mass.load_mass_model("cs1", DENSITY)


def values_of(scenario, **change):
    present = design_search.design_values(scenario["rocket"]["geometry"])
    return {**present, **change}


def built(scenario, model, **change):
    return fin_models.design_scenario(scenario, model, values_of(scenario, **change))


@pytest.fixture(scope="module")
def present(cs1, model):
    return built(cs1, model)


@pytest.fixture(scope="module")
def analysed(present):
    return fin_flight.analyse(present, SETTINGS)


# -- mass ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "cg", "margin"), [("cs1", 0.900, 3.58), ("cs2a", 0.956, 3.37), ("cs2b", 1.052, 2.45)]
)
def test_the_present_rocket_has_the_estimated_cg_and_margin(case, cg, margin):
    scenario = load_case(case)
    geometry = scenario["rocket"]["geometry"]
    mass = fin_mass.load_mass_model(case, DENSITY)
    lift_off = mass.wet(geometry)
    assert lift_off.cg == pytest.approx(cg, abs=0.001)
    assert design_search.static_margin(geometry, geometry, lift_off.cg) == pytest.approx(
        margin, abs=0.02
    )
    assert mass.dry(geometry).mass == pytest.approx(scenario["rocket"]["dry_mass"], rel=1e-12)


def test_the_scenario_carries_this_mass_model(cs1, present, model):
    geometry = cs1["rocket"]["geometry"]
    dry = model.dry(geometry)
    assert present["rocket"]["cg_dry"] == pytest.approx(dry.cg)
    assert present["rocket"]["inertia_dry"]["pitch"] == pytest.approx(dry.inertia)
    assert present["motor"]["propellant_station"] == pytest.approx(model.propellant.cg)
    assert present["motor"]["nozzle_station"] == pytest.approx(present["rocket"]["length"])


def test_fin_mass_and_inertia_by_hand(cs1):
    geometry = cs1["rocket"]["geometry"]
    fins = geometry["fins"]
    chord, span, t = fins["root_chord"], fins["semispan"], fins["thickness"]
    radius = 0.03  # motor tube of cs1
    one = DENSITY * chord * span * t
    x = fins["station"] + chord / 2 + fins["sweep_length"] / 2
    found = fin_mass.fin_set(geometry, DENSITY)
    assert found.mass == pytest.approx(3 * one)
    assert found.cg == pytest.approx(x)
    # one swept plate: along the axis c^2/12 + s_w^2/12; 3 fins see half of the radial part
    along = chord**2 / 12 + fins["sweep_length"] ** 2 / 12
    radial = (radius + span / 2) ** 2 + span**2 / 12
    assert found.inertia == pytest.approx(3 * one * (along + radial / 2))


def test_a_longer_fin_changes_mass_cg_and_inertia(cs1, model):
    geometry = cs1["rocket"]["geometry"]
    bigger = design_search.with_design(geometry, {"fin_semispan": 0.12})
    before, after = model.airframe(geometry), model.airframe(bigger)
    old, new = fin_mass.fin_set(geometry, DENSITY), fin_mass.fin_set(bigger, DENSITY)
    mass = before.mass - old.mass + new.mass
    cg = (before.mass * before.cg - old.mass * old.cg + new.mass * new.cg) / mass
    inertia = (
        before.inertia
        + before.mass * (before.cg - cg) ** 2
        - (old.inertia + old.mass * (old.cg - cg) ** 2)
        + (new.inertia + new.mass * (new.cg - cg) ** 2)
    )
    assert after.mass == pytest.approx(mass)
    assert after.cg == pytest.approx(cg)
    assert after.inertia == pytest.approx(inertia)
    assert after.mass > before.mass and after.cg > before.cg and after.inertia > before.inertia


def test_a_user_with_only_a_cg_gets_the_same_rocket(cs1, model):
    geometry = cs1["rocket"]["geometry"]
    airframe = model.airframe(geometry)
    spec = {"cg_dry": airframe.cg, "inertia_pitch_dry": airframe.inertia}
    other = fin_mass.load_mass_model("cs1", DENSITY, spec)
    bigger = design_search.with_design(geometry, {"fin_semispan": 0.12})
    assert other.airframe(bigger).cg == pytest.approx(model.airframe(bigger).cg)
    assert other.airframe(bigger).inertia == pytest.approx(model.airframe(bigger).inertia)


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"cg_dry": 0.8},
        {"cg_dry": 0.8, "inertia_pitch_dry": 1.0, "part": [{"name": "a", "mass": 5, "x": 1}]},
        {"cg_dry": 0.8, "inertia_pitch_dry": 0.001},  # less than the fins alone give
        {"part": [{"name": "a", "mass": -1.0, "x": 1.0}]},
        {"part": [{"name": "a", "mass": 5.7, "x": 9.0}]},  # outside the rocket
        {"part": [{"name": "a", "mass": 2.0, "x": 1.0}]},  # far from dry_mass
    ],
)
def test_bad_mass_inputs_are_refused(spec):
    with pytest.raises(ValueError):
        fin_mass.load_mass_model("cs1", DENSITY, spec)


# -- criterion and formulas ----------------------------------------------------------------------

GOOD = {
    "margin_min_cal": 2.0,
    "margin_max_cal": 4.0,
    "damping_min": 0.1,
    "damping_max": 0.2,
    "alpha_max_deg": 8.0,
    "flutter_margin": 2.0,
    "margin_incidence_min_cal": 1.4,
}


def test_a_good_design_fails_nothing():
    assert fin_settings.acceptance(GOOD, LIMITS) == []
    without_flight = {k: v for k, v in GOOD.items() if k != "alpha_max_deg"}
    assert fin_settings.acceptance(without_flight, LIMITS) == []


@pytest.mark.parametrize(
    ("key", "value", "failure"),
    [
        ("margin_min_cal", 1.4, "margin_low"),
        ("margin_max_cal", 6.1, "margin_high"),
        ("damping_min", 0.04, "damping_low"),
        ("damping_min", math.nan, "damping_low"),
        ("damping_max", 0.31, "damping_high"),
        ("margin_incidence_min_cal", 0.99, "incidence_low"),
        ("alpha_max_deg", 15.1, "alpha"),
        ("flutter_margin", 1.4, "flutter"),
    ],
)
def test_each_criterion_fails_on_its_own(key, value, failure):
    assert fin_settings.acceptance({**GOOD, key: value}, LIMITS) == [failure]


def test_pitch_damping_by_hand():
    slope = np.array([[2.0], [10.0]])
    station = np.array([[0.2], [1.5]])
    found = fin_models.pitch_damping(slope, station, np.array([0.9]), 0.08)
    by_hand = -2 * (2.0 * (0.7 / 0.08) ** 2 + 10.0 * (0.6 / 0.08) ** 2)
    assert found[0] == pytest.approx(by_hand)


def test_flutter_speed_by_hand():
    # present fin: AR = s^2 / area = 0.8, taper 1, t/c = 0.025
    denominator = 1.337 * 0.8**3 * 101325 * 2
    numerator = 5.0e9 * (0.8 + 2) * 0.025**3
    found = fin_models.flutter_speed(340.0, 101325.0, 5.0e9, 0.08, 0.1, 0.1, 0.0025)
    assert found == pytest.approx(340.0 * math.sqrt(numerator / denominator))


# -- analysis ------------------------------------------------------------------------------------


def test_more_span_gives_more_margin_and_damping(cs1, model, analysed):
    wider = fin_flight.analyse(built(cs1, model, fin_semispan=0.10), SETTINGS)
    for key in ("margin_min_cal", "margin_max_cal", "damping_min"):
        assert wider.values[key] > analysed.values[key]
    assert wider.values["flutter_margin"] < analysed.values["flutter_margin"]


def test_the_window_starts_at_the_rail_and_stops_when_slow(analysed):
    series = analysed.series
    assert series["t_s"][0] >= analysed.rail_exit_time
    assert series["speed_m_s"][-1] >= SETTINGS["window"]["speed_cutoff"] - 1e-9
    assert series["t_s"][-1] <= analysed.apogee_time


def test_planar_oscillation_follows_the_linear_formula(present):
    """Free oscillation after a wind step, after burnout (slowly changing speed)."""
    settings = copy.deepcopy(SETTINGS)
    settings["wind"] = {**settings["wind"], "speed": 0.0, "gust": 5.0, "gust_height": 500.0}
    linear = fin_flight.analyse(present, settings)
    c_mq = -900.0
    flight = fin_flight.planar(present, settings, c_mq, max_step=0.005, duration=9.0)
    t, alpha = flight["t_s"], flight["alpha_deg"]
    after = t > flight["gust_time"] + 0.02
    t, alpha = t[after], alpha[after]
    turns = np.flatnonzero((np.diff(alpha[:-1]) * np.diff(alpha[1:])) < 0) + 1
    assert len(turns) >= 4
    period = 2 * np.mean(np.diff(t[turns[:4]]))
    swings = np.abs(np.diff(alpha[turns[:4]]))
    decrement = 2 * np.mean(np.log(swings[:-1] / swings[1:]))
    zeta = decrement / math.hypot(2 * math.pi, decrement)

    middle = float(np.mean(t[turns[:4]]))
    omega, ratio = linear.linear_at(middle, c_mq)
    assert 2 * math.pi / period == pytest.approx(omega * math.sqrt(1 - ratio**2), rel=0.05)
    assert zeta == pytest.approx(ratio, rel=0.15)


def test_planar_static_margin_is_that_of_the_linear_analysis(present):
    flight = fin_flight.planar(present, SETTINGS, -900.0, max_step=0.01, duration=2.0)
    expected = fin_models.static_margin_of(present, flight["mach"], flight["mass_kg"])
    assert flight["static_margin_cal"] == pytest.approx(expected, abs=0.01)


def test_settle_time_ignores_a_late_rise():
    t = np.arange(0.0, 10.0, 0.5)
    alpha = np.where((t < 2.0) | (t > 8.0), 5.0, 1.0)
    assert fin_flight.settle_time(t, alpha, 1.0, 2.0) == pytest.approx(1.0)
    assert math.isnan(fin_flight.settle_time(t, np.full(t.size, 5.0), 1.0, 2.0))


# -- body lift at incidence ----------------------------------------------------------------------


def test_body_planform_of_cones_and_tubes_by_hand(cs1):
    geometry = copy.deepcopy(cs1["rocket"]["geometry"])
    geometry["nose"]["shape"] = "conical"
    shape = VehicleGeometry.model_validate(geometry)
    parts, start = [], 0.0
    # (length, fore diameter, aft diameter) of cs1; a trapezoid each
    for length, fore, aft in [
        (0.3, 0.0, 0.08),
        (0.85, 0.08, 0.08),
        (0.1, 0.08, 0.06),
        (0.3357, 0.06, 0.06),
        (0.0361, 0.06, 0.0483),
    ]:
        area = length * (fore + aft) / 2
        parts.append((area, start + length * (fore + 2 * aft) / (3 * (fore + aft))))
        start += length
    total = sum(a for a, _ in parts)
    area, centroid = fin_models.body_planform(shape)
    assert area == pytest.approx(total)
    assert centroid == pytest.approx(sum(a * x for a, x in parts) / total)


def test_margin_at_incidence_by_hand(cs1):
    shape = VehicleGeometry.model_validate(cs1["rocket"]["geometry"])
    area, x_body = fin_models.body_planform(shape)
    angle = math.radians(5.0)
    linear = 12.0 * angle
    body = 1.1 * area / shape.reference_area * math.sin(angle) ** 2
    x_cp = (linear * 1.2 + body * x_body) / (linear + body)
    found = fin_models.margin_at_incidence(shape, 12.0, 1.2, 0.9, 5.0)
    assert found == pytest.approx((x_cp - 0.9) / shape.reference_diameter)
    assert found < (1.2 - 0.9) / shape.reference_diameter


def test_the_analysis_has_the_margin_at_incidence_and_at_lift_off(present, analysed):
    values, series = analysed.values, analysed.series
    assert values["margin_incidence_min_cal"] == pytest.approx(series["margin_incidence_cal"].min())
    assert values["margin_incidence_rail_cal"] == series["margin_incidence_cal"][0]
    assert np.all(series["margin_incidence_cal"] < series["margin_cal"])
    # the number QA estimated by hand for the present cs1 fin at rail exit
    assert values["margin_incidence_rail_cal"] == pytest.approx(2.60, abs=0.05)
    lift_off = fin_models.static_margin_of(
        present,
        series["mach"][0],
        present["rocket"]["dry_mass"] + present["motor"]["propellant_mass"],
    )
    assert values["margin_liftoff_cal"] == pytest.approx(np.ravel(lift_off).item(), abs=1e-6)
    assert values["margin_liftoff_cal"] < values["margin_rail_cal"]
    assert "margin_liftoff_cal" not in [check[1] for check in fin_settings.CHECKS]


# -- damping and window --------------------------------------------------------------------------


def test_the_damping_ratio_is_that_of_the_pitch_moment_alone(analysed):
    s, c_mq = analysed.series, analysed.values["c_mq_rail"]
    c = -c_mq * s["damping_per_c_mq"][0] + s["jet"][0]
    assert s["damping_ratio"][0] == pytest.approx(c / (2 * math.sqrt(s["k"][0])))
    assert analysed.values["damping_min"] == pytest.approx(s["damping_ratio"].min())
    assert "pitch_only_damping_min" not in analysed.values
    assert (LIMITS["min_damping_ratio"], LIMITS["max_damping_ratio"]) == (0.05, 0.3)


def test_rail_exit_is_always_read_even_below_the_speed_cut_off(present, analysed):
    settings = copy.deepcopy(SETTINGS)
    settings["window"]["speed_cutoff"] = 1000.0
    found = fin_flight.analyse(present, settings)
    assert found.series["t_s"].tolist() == [found.rail_exit_time]
    assert found.values["margin_rail_cal"] == pytest.approx(analysed.values["margin_rail_cal"])
    flight = fin_flight.planar(present, settings, -900.0, max_step=0.01, duration=2.0)
    assert flight["t_s"].size == 1
    assert flight["t_s"][0] >= flight["rail_exit_time"]


# -- search and remarks --------------------------------------------------------------------------


@pytest.mark.parametrize("divide", [1, 4])
def test_the_grid_never_exceeds_its_upper_bound(divide):
    values = fin_search.axis_values({"lower": 0.04, "upper": 0.16, "step": 0.025}, divide)
    assert values[0] == 0.04
    assert 0.16 - 0.025 / divide < values[-1] <= 0.16 + 1e-9


def test_the_last_grid_value_counts_as_the_grid_bound():
    settings = copy.deepcopy(SETTINGS)
    settings["grid"]["semispan"] = {"lower": 0.04, "upper": 0.16, "step": 0.025}
    line = {"semispan_m": 0.14, "root_chord_m": 0.1, "thickness_m": 0.0025}
    assert any("GRID BOUND" in note for note in fin_report.grid_edges(line, settings))


def test_values_within_3_percent_of_a_limit_are_flagged():
    line = {**GOOD, "margin_incidence_min_cal": 2.0, "flutter_margin": 1.53, "damping_min": 0.0498}
    notes = " | ".join(fin_report.near_limits(line, LIMITS))
    assert "min_flutter_margin" in notes and "min_damping_ratio" in notes
    assert "within model accuracy" in notes
    assert "max_static_margin_cal" not in notes
    line = {**line, "flutter_margin": 1.6, "damping_min": 0.06}
    assert fin_report.near_limits(line, LIMITS) == []


def test_conditions_say_what_body_lift_is_used_for(model, cs1):
    text = fin_report.conditions_line(SETTINGS, model, 0.9, None, 2000.0)
    assert "WITHOUT body lift" in text and "K = 1.1" in text and "5 deg" in text
    assert "," not in text
    assert "mirrored pair" in fin_report.FLUTTER_NOTE and "0.4" in fin_report.FLUTTER_NOTE


# -- CFD file ------------------------------------------------------------------------------------


def cfd_file(path, scenario, rows=None, factor=1.0, mach=None, shift=0.0, rocket="cs1"):
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    fins = geometry.fins
    mach = np.linspace(0.0, 1.0, 201) if mach is None else mach
    cn, x_cp = fin_models.total_normal(*fin_models.lift(geometry, mach))
    cx = np.interp(mach, *fin_cfd.cx_table(scenario))
    head = [
        "# SYNTHETIC test data, NOT CFD",
        f"# rocket = {rocket}",
        "# fin = same",
        f"# semispan_m = {fins.semispan!r}",
        f"# root_chord_m = {fins.root_chord!r}",
        f"# tip_chord_m = {fins.tip_chord!r}",
        f"# sweep_m = {fins.sweep_length!r}",
        f"# thickness_m = {fins.thickness!r}",
        f"# reference_area_m2 = {geometry.reference_area!r}",
        "mach,cn_alpha_per_rad,x_cp_m,cx",
    ]
    if rows is None:
        table = zip(mach, factor * cn, x_cp + shift, cx, strict=True)
        rows = [f"{m:.6f},{a:.9f},{b:.9f},{c:.9f}" for m, a, b, c in table]
    path.write_text("\n".join([*head, *rows]) + "\n")
    return path


def test_cfd_with_the_analytical_values_changes_nothing(tmp_path, present, analysed):
    cfd = fin_cfd.read_cfd_fin(cfd_file(tmp_path / "same_SYNTHETIC.csv", present), "cs1")
    assert cfd.synthetic and cfd.name == "same"
    other = fin_flight.analyse(present, SETTINGS, cfd=cfd)
    for key, value in analysed.values.items():
        assert other.values[key] == pytest.approx(value, rel=2e-4), key
    assert other.apogee == pytest.approx(analysed.apogee, abs=0.5)


def test_cfd_with_less_lift_and_a_forward_cp_is_seen(tmp_path, present, analysed):
    path = cfd_file(tmp_path / "less_SYNTHETIC.csv", present, factor=0.8, shift=-0.04)
    other = fin_flight.analyse(present, SETTINGS, cfd=fin_cfd.read_cfd_fin(path, "cs1"))
    # 4 cm forward is half a calibre
    for key in ("margin_min_cal", "margin_max_cal"):
        assert other.values[key] == pytest.approx(analysed.values[key] - 0.5, abs=0.02)
    assert other.values["frequency_max_hz"] < analysed.values["frequency_max_hz"]
    assert other.values["flutter_margin"] == pytest.approx(
        analysed.values["flutter_margin"], rel=1e-3
    )


def test_cfd_outside_its_mach_range_is_refused(tmp_path, present):
    path = cfd_file(tmp_path / "short.csv", present, mach=np.linspace(0.0, 0.3, 5))
    with pytest.raises(ValueError, match="Mach"):
        fin_flight.analyse(present, SETTINGS, cfd=fin_cfd.read_cfd_fin(path, "cs1"))


def test_a_cfd_file_of_another_rocket_is_refused(tmp_path, present):
    path = cfd_file(tmp_path / "cs2a.csv", present, rocket="cs2a")
    with pytest.raises(ValueError, match="cs2a"):
        fin_cfd.read_cfd_fin(path, "cs2b")
    text = path.read_text().replace("# rocket = cs2a\n", "")
    path.write_text(text)
    with pytest.raises(ValueError, match="rocket"):
        fin_cfd.read_cfd_fin(path, "cs2a")


def test_the_mass_model_knows_its_rocket(model):
    assert model.rocket == "cs1"


@pytest.mark.parametrize(
    "rows",
    [
        ["0.0,12,1.2,0.5"],  # one point
        ["0.0,12,1.2,0.5", "0.0,12,1.2,0.5"],  # Mach not ascending
        ["0.0,-12,1.2,0.5", "1.0,12,1.2,0.5"],
        ["0.0,12,-1.0,0.5", "1.0,12,1.2,0.5"],  # CP ahead of the nose tip
        ["0.0,12,1.2,nan", "1.0,12,1.2,0.5"],
        ["0.0,12,1.2", "1.0,12,1.2"],  # columns do not match the header
    ],
)
def test_bad_cfd_values_are_refused(tmp_path, present, rows):
    with pytest.raises(ValueError):
        fin_cfd.read_cfd_fin(cfd_file(tmp_path / "bad.csv", present, rows=rows), "cs1")


def test_the_present_case_file_is_not_changed_by_a_design(cs1, model):
    before = copy.deepcopy(cs1)
    built(cs1, model, fin_semispan=0.1)
    assert cs1 == before
    assert read_toml("cases", "cs1")["rocket"] == "cs1"


def test_bad_settings_are_refused(tmp_path):
    text = fin_settings.SETTINGS_FILE.read_text()
    for old, new in [
        ("max_static_margin_cal = 6.0", "max_static_margin_cal = 1.0"),
        ("shear_modulus = 5.0e9", "shear_modulus = -1.0"),
        ("lower = 0.04, upper = 0.16", "lower = 0.16, upper = 0.04"),
        ("gust = 3.0 ", "gust = -2.0 "),
        ("settle_angle_deg = 2.0", "settle_angle_deg = -1.0"),
        ("[window]", "min_static_margin_call = 3\n[window]"),
        ("[window]", "[extra]\na = 1\n[window]"),
        ("speed = 3.0", "speed = 3.0\nsped = 1"),
        ("step = 0.01 }", "step = 0.01, stpe = 1 }"),
        ("taper = 1.0", "taper = 1.0\nsweep = 1"),
        ("refine = 4", "refine = 2.5"),
        ("incidence_deg = 5.0", "incidence_deg = -5.0"),
        ("min_incidence_margin_cal = 1.0", ""),
    ]:
        path = tmp_path / "fins.toml"
        assert old in text, old
        path.write_text(text.replace(old, new))
        with pytest.raises(ValueError):
            fin_settings.load_settings(path)
