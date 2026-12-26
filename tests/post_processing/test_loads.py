"""Internal loads: hand cases, closure, symmetry, worst-case search, and the MATLAB reference.

tests/reference/loads_matlab.csv holds the numbers of rocket_loads_2.m run in MATLAB; its header
states the version and the inputs, which are repeated below.
"""

import copy
import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from utils.post_processing import load_forces, load_structure, load_sweep, loads
from utils.post_processing.load_forces import FlightState

REFERENCE = Path(__file__).parents[1] / "reference" / "loads_matlab.csv"


@pytest.fixture(scope="module")
def structure():
    return load_structure.load_structure("example")


# ---- hand cases ---------------------------------------------------------------------------------


def brute_force(solution, cut):
    """N, V, M at one cut, summed item by item (independent of internal_loads)."""
    n = v = m = 0.0
    for x, fx, fy in zip(solution.x, solution.fx, solution.fy, strict=True):
        if x < cut:
            n -= fx
            v += fy
            m += fy * (cut - x)
    return n, v, m


def test_uniform_bar_under_end_thrust_has_linear_axial_force():
    count, length, thrust = 1000, 2.0, 500.0
    xm = (np.arange(count) + 0.5) * length / count
    wm = np.full(count, 30.0 / count)
    external = loads.point_loads(length, fx=-thrust)
    solution = loads.solve_case(xm, wm, 9.81, (1, 0), external, loads.FREE)

    cuts = np.linspace(0.1, 1.9, 19)
    n, v, m = loads.internal_loads(solution, cuts)

    np.testing.assert_allclose(n, -thrust * cuts / length, rtol=1e-9)
    np.testing.assert_allclose(v, 0, atol=1e-9)
    np.testing.assert_allclose(m, 0, atol=1e-9)


def test_uniform_free_beam_with_central_force_has_known_shear_and_moment():
    count, length, force = 2000, 2.0, 100.0
    xm = (np.arange(count) + 0.5) * length / count
    wm = np.full(count, 20.0 / count)
    external = loads.point_loads(length / 2, fy=force)
    solution = loads.solve_case(xm, wm, 9.81, (1, 0), external, loads.FREE)

    cuts = np.array([0.5, 0.999, 1.5])
    _, v, m = loads.internal_loads(solution, cuts)

    # Uniform inertia force -F/L per metre; the applied force adds F beyond the middle.
    expected_v = -force * cuts / length + force * (cuts > length / 2)
    expected_m = -force * cuts**2 / (2 * length) + force * np.clip(cuts - length / 2, 0, None)
    np.testing.assert_allclose(v, expected_v, rtol=1e-6)
    np.testing.assert_allclose(m, expected_m, rtol=1e-5)


def test_point_masses_on_a_massless_beam_on_two_supports():
    # 10 N at x = 1 m between supports at 0 and 4 m: reactions 7.5 N and 2.5 N.
    solution = loads.solve_case(
        np.array([1.0]),
        np.array([10.0]),
        9.81,
        (0, -1),
        loads.point_loads([]),
        loads.Support("two", (0.0, 4.0)),
    )
    np.testing.assert_allclose(solution.reaction.fy, [7.5, 2.5])
    _, v, m = loads.internal_loads(solution, [0.5, 2.0])
    np.testing.assert_allclose(v, [7.5, -2.5])
    np.testing.assert_allclose(m, [3.75, 5.0])


def test_standing_rocket_is_in_compression_under_what_is_above(structure):
    solution = load_forces.standing_case(structure)
    n, v, m = loads.internal_loads(solution, structure.joint_x)
    assert n[0] == pytest.approx(-1.5)  # the nose section alone
    assert n[1] == pytest.approx(-9.5)  # plus the upper tube and its component
    assert np.all(n < 0)
    np.testing.assert_allclose([v, m], 0, atol=1e-9)


def test_screw_formula_by_hand():
    axial, across, resultant = loads.screw_loads(
        np.array(-100.0), np.array(80.0), np.array(19.0), 20, 0.038
    )
    assert axial == pytest.approx((100 + 2 * 19 / 0.038) / 20)
    assert across == pytest.approx(4.0)
    assert resultant == pytest.approx(np.hypot(55.0, 4.0))
    assert np.isnan(loads.screw_loads(1.0, 1.0, 1.0, 1, np.nan)[2])  # a latch


def test_section_stress_of_a_tube():
    area = np.pi / 4 * (0.08**2 - 0.075**2)
    inertia = np.pi / 64 * (0.08**4 - 0.075**4)
    stress = loads.section_stress(-200.0, 30.0, 0.08, 0.0025)
    assert stress == pytest.approx(200 / area + 30 * 0.04 / inertia)


# ---- closure, superposition, symmetry -----------------------------------------------------------


def all_cases(structure):
    state = FlightState(
        q=18000.0,
        alpha_deg=7.0,
        thrust=500.0,
        propellant=0.7,
        brake_opening=0.8,
        flap_jam=1,
        fin_side_force=15.0,
    )
    return {
        "powered": load_forces.ascent_case(structure, state),
        "coasting": load_forces.ascent_case(structure, dataclasses.replace(state, thrust=0.0)),
        "chute": load_forces.chute_case(structure, state, 1, theta_deg=75.0)[0],
        "steady": load_forces.chute_case(structure, state, 0, steady=True)[0],
        "standing": load_forces.standing_case(structure),
        "carried": load_forces.carried_case(structure),
    }


def test_loads_close_at_the_tail_and_match_an_item_by_item_sum(structure):
    for name, solution in all_cases(structure).items():
        np.testing.assert_allclose(loads.closure(solution), 0, atol=1e-7, err_msg=name)
        cuts = np.linspace(0.013, structure.length - 0.013, 23)
        expected = np.array([brute_force(solution, cut) for cut in cuts]).T
        np.testing.assert_allclose(
            loads.internal_loads(solution, cuts), expected, atol=1e-8, err_msg=name
        )


def test_forces_superpose_and_a_new_force_needs_no_change_to_the_mechanics(structure):
    state = FlightState(q=10000.0, alpha_deg=5.0, thrust=400.0, propellant=1.0)

    def side_jet(structure, state):
        return loads.point_loads(0.3, fy=40.0)

    def of(forces):
        solution = load_forces.ascent_case(structure, state, forces)
        return np.array(loads.internal_loads(solution, structure.joint_x))

    base = load_forces.ASCENT_FORCES
    np.testing.assert_allclose(of((*base, side_jet)), of(base) + of((side_jet,)), atol=1e-9)


def test_reversing_alpha_mirrors_shear_and_moment(structure):
    state = FlightState(q=18000.0, alpha_deg=9.0, thrust=500.0, propellant=0.5)
    plus = loads.internal_loads(load_forces.ascent_case(structure, state), structure.joint_x)
    minus = loads.internal_loads(
        load_forces.ascent_case(structure, dataclasses.replace(state, alpha_deg=-9.0)),
        structure.joint_x,
    )
    np.testing.assert_allclose(minus[0], plus[0])
    np.testing.assert_allclose(minus[1], -plus[1], atol=1e-9)
    np.testing.assert_allclose(minus[2], -plus[2], atol=1e-9)


def test_thrust_puts_the_airframe_ahead_of_the_motor_in_compression(structure):
    solution = load_forces.ascent_case(structure, FlightState(q=0.0, thrust=500.0, propellant=1.0))
    n, _, _ = loads.internal_loads(solution, structure.joint_x)
    assert np.all(n[:3] < 0)  # joints ahead of the thrust point (1.13 m) are pushed
    assert np.all(n[3:] > 0)  # the masses behind it are pulled along


def test_screw_study_equals_matlab():
    structure = reference_structure()
    motor_peak = structure.motor["peak_thrust"]
    ground = [load_forces.standing_case(structure), load_forces.carried_case(structure)]
    envelopes = [
        load_sweep.normal_envelope(structure, 240.0, 12.0, motor_peak, 200.0, 12.0),
        load_sweep.brake_envelope(structure, 200.0, 12.0, motor_peak, 200.0, 12.0),
        load_sweep.chute_envelope(structure, (55.0, 32.0), 200.0),
    ]
    swept = [load_sweep.sweep(structure, cases, points=2) for cases in envelopes]
    rows = load_sweep.screw_study(structure, swept)
    n, v, m = np.stack([loads.internal_loads(s, structure.joint_x) for s in ground], axis=1)
    radius = np.array([joint.radius for joint in structure.joints])

    study = [
        np.fmax(
            [row[joint.tag] for joint in structure.joints],
            loads.screw_loads(n, v, m, row["screws"], radius)[2].max(axis=0),
        )
        for row in rows
    ]

    assert_same(np.ravel(study), matlab_reference()[("screw_study", "worst")], "screw study")


# ---- worst case and flight states ----------------------------------------------------------------


def test_worst_case_is_found_at_the_known_sample(structure):
    q = [1000.0, 25000.0, 5000.0]
    states = [FlightState(q=value, alpha_deg=8.0, mach=value / 1e5) for value in q]
    swept = load_sweep.sweep(structure, states)
    rows = load_sweep.worst_rows(structure, "flight", states, [0.1, 0.2, 0.3], swept)

    by_key = {(row["joint"], row["load"]): row for row in rows}
    for joint in structure.joints[1:]:
        for load in ("shear", "moment", "screw", "governing"):
            assert by_key[(joint.name, load)]["time_s"] == 0.2, (joint.name, load)
    governing = by_key[(structure.joints[1].name, "governing")]
    screw = by_key[(structure.joints[1].name, "screw")]
    assert governing["value"] == pytest.approx(1000.0 / screw["value"] - 1)
    assert (structure.joints[0].name, "screw") not in by_key  # a latch has no screw load


def test_alpha_from_a_gust_is_capped_and_zero_on_the_rail():
    air_speed = np.array([0.0, 10.0, 200.0, 5.0])
    on_rail = np.array([True, False, False, False])
    used, raw = load_sweep.gust_alpha(air_speed, 10.0, on_rail)
    np.testing.assert_allclose(raw, [90.0, 45.0, np.degrees(np.arctan(0.05)), 63.4349488])
    np.testing.assert_allclose(used, [0.0, 15.0, np.degrees(np.arctan(0.05)), 15.0])


def test_flight_states_come_from_the_flight(structure):
    from rocket_physics import api

    from utils.case.load_case import load_case

    scenario = load_case("cs1")
    result = api.run_simulation("flight", scenario)
    history = api.flight_history(scenario, result)
    flight = load_sweep.flight_states(result, history, gust=10.0)

    apogee = next(e.time for e in result.events.events if e.kind == "apogee")
    assert flight.t[-1] <= apogee
    assert flight.states[0].propellant == pytest.approx(1.0)
    assert flight.states[-1].propellant == pytest.approx(0.0, abs=1e-6)
    assert max(s.q for s in flight.states) == pytest.approx(history.dynamic_pressure.max())
    assert np.all([s.alpha_deg <= 15.0 for s in flight.states])


# ---- the structure file is checked ---------------------------------------------------------------


@pytest.fixture
def build(monkeypatch):
    """The example structure after `edit(tables)`."""
    original = load_structure.read_toml("structure", "example")

    def _build(edit):
        tables = copy.deepcopy(original)
        edit(tables)
        monkeypatch.setattr(load_structure, "read_toml", lambda folder, name: tables)
        return load_structure.load_structure("example")

    return _build


BAD_FILES = {
    "unknown table": (lambda t: t.update(fin={}), "fin"),
    "misspelled key": (lambda t: t["joint"][1].update(screw_alowable=1.0), "screw_alowable"),
    "missing key": (lambda t: t["section"][0].pop("weight"), "weight"),
    "no bolt circle": (lambda t: t["joint"][1].pop("bolt_circle"), "bolt_circle"),
    "zero bolt circle": (lambda t: t["joint"][1].update(bolt_circle=0.0), "bolt_circle"),
    "two screws": (lambda t: t["joint"][1].update(screws=2), "screws"),
    "latch with circle": (lambda t: t["joint"][0].update(bolt_circle=0.07), "bolt_circle"),
    "bad allowable": (lambda t: t["joint"][1].update(screw_allowable=-5.0), "screw_allowable"),
    "thrust point": (lambda t: t["motor"].update(thrust_at="Fwd"), "thrust_at"),
    "negative weight": (lambda t: t["mass"][0].update(weight=-6.0), "weight"),
    "negative length": (lambda t: t["section"][2].update(length=-0.2), "length"),
    "thick wall": (lambda t: t["section"][0].update(wall=0.05), "wall"),
    "nan": (lambda t: t["section"][0].update(diameter=float("nan")), "diameter"),
    "no slices": (lambda t: t.update(slices=0), "slices"),
    "no fin span": (lambda t: t["fins"].update(span=0.0), "span"),
    "duplicate tag": (lambda t: t["joint"][2].update(tag="Upper_Airbrake"), "tag"),
    "mass outside": (lambda t: t["mass"][0].update(x=0.3), "x"),
    "motor as a mass": (lambda t: t["mass"][0].update(name="Motor"), "Motor"),
    "motor too long": (lambda t: t["motor"].update(length=0.6), "length"),
    "motor too wide": (lambda t: t["motor"].update(diameter=0.079), "diameter"),
    "propellant": (lambda t: t["motor"].update(propellant_mass=2.0), "propellant_mass"),
    "brake at the end": (lambda t: t["brake"].update(x=0.2), "x"),
    "support outside": (lambda t: t["ground"].update(carry_x=[0.45, 2.0]), "carry_x"),
    "nose drag outside": (lambda t: t["aero"].update(nose_drag_x=0.5), "nose_drag_x"),
}


@pytest.mark.parametrize(("edit", "word"), BAD_FILES.values(), ids=BAD_FILES)
def test_a_bad_structure_file_is_refused_with_the_file_and_the_key(build, edit, word):
    with pytest.raises(ValueError, match="config/structure/example.toml") as error:
        build(edit)
    assert word in str(error.value)


def test_a_latch_holding_force_gives_a_margin_against_tension(build):
    structure = build(lambda t: t["joint"][0].update(screw_allowable=20.0))
    solution_states = [FlightState(q=0.0)]
    swept = load_sweep.sweep(structure, solution_states, points=2)
    pulled = dataclasses.replace(swept, n=np.full_like(swept.n, 8.0))
    rows = load_sweep.worst_rows(structure, "x", solution_states, None, pulled)

    row = next(
        r for r in rows if r["joint"] == structure.joints[0].name and r["load"] == "governing"
    )
    assert row["value"] == pytest.approx(20.0 / 8.0 - 1)
    assert row["utilisation"] == pytest.approx(8.0 / 20.0)


def test_joints_without_a_margin_are_listed(structure):
    notes = load_structure.unchecked_joints(structure)
    assert len(notes) == 1
    assert structure.joints[0].name in notes[0]
    assert "NOT CHECKED" in notes[0]


@pytest.mark.parametrize("gust", [-1.0, float("nan"), float("inf")])
def test_a_gust_that_is_not_a_speed_is_refused(flown_cs1, gust):
    result, history = flown_cs1
    with pytest.raises(ValueError, match="gust"):
        load_sweep.flight_states(result, history, gust)


# ---- what is compared with the flight ------------------------------------------------------------


@pytest.fixture(scope="module")
def flown_cs1():
    from rocket_physics import api

    from utils.case.load_case import load_case

    scenario = load_case("cs1")
    result = api.run_simulation("flight", scenario)
    return result, api.flight_history(scenario, result)


def test_rail_samples_count_for_axial_force_only_and_are_marked(structure, flown_cs1):
    flight = load_sweep.flight_states(*flown_cs1, gust=10.0)
    cases = load_sweep.flight_cases(flight)
    swept = load_sweep.sweep(structure, cases, points=2)
    rail = flight.on_rail
    np.testing.assert_allclose(swept.v[rail], 0, atol=1e-9)
    np.testing.assert_allclose(swept.m[rail], 0, atol=1e-9)

    rows = load_sweep.worst_rows(structure, "flight", cases, flight.t, swept)
    by_key = {(r["joint"], r["load"]): r for r in rows}
    joint = structure.joints[2].name  # peak thrust, on the rail, compresses it most
    assert by_key[(joint, "compression")]["value"] == pytest.approx(-swept.n[:, 2].min())
    assert by_key[(joint, "compression")]["case"] == "flight, ON THE RAIL"
    assert by_key[(joint, "shear")]["case"] == "flight"
    assert by_key[(joint, "moment")]["case"] == "flight"


def test_mismatches_cover_drag_mass_and_motor(structure, flown_cs1):
    flight = load_sweep.flight_states(*flown_cs1, gust=10.0)
    motor = {"propellant_mass": 0.99, "case_mass": 0.695, "case_length": 0.4878, "diameter": 0.054}
    rows = load_sweep.mismatches(structure, flight, motor)
    by_key = {(r["quantity"], r["when"]): r for r in rows}

    for when in ("max q", "burnout", "largest while coasting"):
        assert ("drag (N)", when) in by_key
    assert by_key[("total mass (kg)", "lift-off")]["flight"] == pytest.approx(flight.flown_mass[0])
    assert by_key[("motor loaded mass (kg)", "")]["flight"] == pytest.approx(1.685)
    assert by_key[("motor length (m)", "")]["structure"] == 0.404
    coasting = by_key[("drag (N)", "largest while coasting")]["difference_pct"]
    assert abs(coasting) >= abs(by_key[("drag (N)", "burnout")]["difference_pct"])


def test_drogue_is_opened_at_the_simulated_and_the_typed_speed(structure, flown_cs1):
    result, history = flown_cs1
    cases = load_sweep.parachute_cases(structure, result, history)
    drogue = {(c.speed_source, round(c.state.air_speed, 1)) for c in cases if c.canopy == 0}
    apogee = next(e.time for e in result.events.events if e.kind == "apogee")
    speed = np.interp(apogee, history.t, history.air_speed)

    assert drogue == {("simulated apogee", round(float(speed), 1)), ("typed speed", 50.0)}
    assert {c.speed_source for c in cases if c.canopy == 1} == {"typed speed"}
    assert all(c.speed_source in c.label for c in cases)


def test_parachute_q_comes_from_the_air_of_the_flight(structure, flown_cs1):
    result, history = flown_cs1
    thin = dataclasses.replace(history, dynamic_pressure=history.dynamic_pressure / 2)
    normal = load_sweep.parachute_cases(structure, result, history)
    halved = load_sweep.parachute_cases(structure, result, thin)

    np.testing.assert_allclose([c.state.q for c in halved], [c.state.q / 2 for c in normal])


def test_mach_above_the_model_range_is_reported(structure, flown_cs1, capsys):
    from utils.post_processing.load_report import print_assumptions

    flight = load_sweep.flight_states(*flown_cs1, gust=10.0)
    fast = [
        dataclasses.replace(s, mach=0.9) if 1.0 <= t <= 2.0 else s
        for s, t in zip(flight.states, flight.t, strict=True)
    ]
    print_assumptions(structure, dataclasses.replace(flight, states=fast), 10.0)

    assert "WARNING: Mach above 0.8" in capsys.readouterr().out


# ---- the MATLAB reference -----------------------------------------------------------------------


def matlab_reference() -> dict:
    values: dict = {}
    with REFERENCE.open(newline="") as file:
        rows = csv.DictReader(line for line in file if not line.startswith("#"))
        for row in rows:
            key = (row["case"], row["quantity"])
            values.setdefault(key, []).append((int(row["index"]), float(row["value"])))
    return {key: np.array([v for _, v in sorted(pairs)]) for key, pairs in values.items()}


def reference_structure():
    """The example with the drag coefficients typed into the MATLAB run."""
    return load_structure.with_drag(
        load_structure.load_structure("example"),
        rocket_cd=0.60,
        brake_cd=1.15,
        parachute_cd=(1.4, 1.55),
    )


def reference_cases(structure) -> dict:
    def state(**changes):
        inputs = {
            "air_speed": 170.0,
            "alpha_deg": 6.0,
            "altitude": 800.0,
            "thrust": 450.0,
            "propellant": 0.6,
            "fin_side_force": 12.0,
        }
        return load_forces.script_state(**(inputs | changes))

    chute = state(air_speed=30.0, altitude=900.0, propellant=0.3, brake_opening=0.8)
    return {
        "powered": load_forces.ascent_case(structure, state()),
        "coasting": load_forces.ascent_case(
            structure, state(alpha_deg=-6.0, thrust=0.0, propellant=0.0)
        ),
        "brakes": load_forces.ascent_case(structure, state(brake_opening=1.0)),
        "flap_stuck": load_forces.ascent_case(structure, state(brake_opening=0.8, flap_jam=1)),
        "chute_open": load_forces.chute_case(structure, chute, 1, theta_deg=60.0)[0],
        "chute_steady": load_forces.chute_case(structure, chute, 1, steady=True)[0],
        "standing": load_forces.standing_case(structure),
        "carried": load_forces.carried_case(structure),
    }


def assert_same(actual, expected, name):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-8, err_msg=name)


def test_single_cases_equal_matlab():
    structure = reference_structure()
    matlab = matlab_reference()
    grid = np.linspace(0, structure.length, 61) + 0.00037
    for name, solution in reference_cases(structure).items():
        joints = loads.internal_loads(solution, structure.joint_x)
        line = loads.internal_loads(solution, grid)
        screws = load_sweep.joint_screw_loads(structure, *joints)
        for letter, at_joints, along in zip("NVM", joints, line, strict=True):
            assert_same(at_joints, matlab[(name, f"joint_{letter}")], f"{name} joint {letter}")
            assert_same(along, matlab[(name, f"line_{letter}")], f"{name} line {letter}")
        for part, value in zip(("axial", "across", "res"), screws, strict=True):
            assert_same(value, matlab[(name, f"screw_{part}")], f"{name} screw {part}")
        assert_same(
            [solution.weight, solution.xcg], matlab[(name, "weight_xcg")], f"{name} weight"
        )
        if (name, "reaction_Fy") in matlab:
            assert_same(solution.reaction.fx, matlab[(name, "reaction_Fx")], name)
            assert_same(solution.reaction.fy, matlab[(name, "reaction_Fy")], name)


def test_barrowman_slopes_and_atmosphere_equal_matlab(structure):
    matlab = matlab_reference()
    x, cna = load_forces.normal_slopes(structure)
    assert_same(x, matlab[("slopes", "x")], "x")
    assert_same(cna, matlab[("slopes", "cna")], "cna")
    assert_same(load_forces.script_atmosphere(800.0), matlab[("atmosphere_800", "rho_snd")], "isa")


def test_worst_case_searches_equal_matlab():
    structure = reference_structure()
    matlab = matlab_reference()
    motor_peak = structure.motor["peak_thrust"]
    groups = {
        "worst_normal": load_sweep.normal_envelope(
            structure, 240.0, 12.0, motor_peak, 200.0, fin_side_force=12.0
        ),
        "worst_brakes": load_sweep.brake_envelope(
            structure, 200.0, 12.0, motor_peak, 200.0, fin_side_force=12.0
        ),
        "worst_chute": load_sweep.chute_envelope(structure, (55.0, 32.0), 200.0),
    }
    for name, cases in groups.items():
        solutions = [case.solve(structure) for case in cases]
        n, v, m = np.stack(
            [loads.internal_loads(s, structure.joint_x) for s in solutions], axis=1
        )
        screw = load_sweep.joint_screw_loads(structure, n, v, m)[2]
        assert_same(len(cases), matlab[(name, "count")][0], f"{name} count")
        assert_same(np.maximum(n.max(0), 0), matlab[(name, "tension")], f"{name} tension")
        assert_same(np.maximum(-n.min(0), 0), matlab[(name, "compression")], f"{name} compr")
        assert_same(np.abs(v).max(0), matlab[(name, "shear")], f"{name} shear")
        assert_same(np.abs(m).max(0), matlab[(name, "moment")], f"{name} moment")
        assert_same(screw.max(0), matlab[(name, "screw")], f"{name} screw")
        stress = load_sweep.peak_stress(structure, solutions)
        assert_same(stress / 1e6, matlab[(name, "stress_MPa")], f"{name} stress")
