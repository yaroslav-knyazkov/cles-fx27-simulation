"""QA checks of the internal loads.

The strict xfail tests are open defects; remove the mark with the fix.
"""

import copy

import numpy as np
import pytest

from utils.case.load_case import load_case, read_toml
from utils.post_processing import load_forces, load_structure, load_sweep, loads
from utils.post_processing.load_forces import FlightState


@pytest.fixture(scope="module")
def data():
    return read_toml("structure", "example")


@pytest.fixture
def build(data, monkeypatch):
    """A Structure from the example file after `edit(tables)`."""

    def _build(edit=lambda tables: None):
        tables = copy.deepcopy(data)
        edit(tables)
        monkeypatch.setattr(load_structure, "read_toml", lambda folder, name: tables)
        return load_structure.load_structure("example")

    return _build


@pytest.fixture(scope="module")
def flown():
    from rocket_physics import api

    scenario = load_case("cs1")
    result = api.run_simulation("flight", scenario)
    history = api.flight_history(scenario, result)
    return history, load_sweep.flight_states(result, history, gust=10.0)


def test_every_state_column_belongs_to_the_same_sample(flown):
    history, flight = flown
    for i in (0, 4, 33, 333, 358, 359, len(flight.states) - 1):
        state = flight.states[i]
        assert flight.t[i] == history.t[i]
        assert (state.q, state.thrust, state.mach, state.air_speed) == (
            history.dynamic_pressure[i],
            history.thrust[i],
            history.mach[i],
            history.air_speed[i],
        )
        left = (history.mass[i] - history.mass.min()) / (history.mass[0] - history.mass.min())
        assert state.propellant == pytest.approx(left, abs=1e-12)
        if flight.on_rail[i]:
            assert state.alpha_deg == 0
        else:
            expected = min(np.degrees(np.arctan(10 / state.air_speed)), 15)
            assert state.alpha_deg == pytest.approx(expected)


def test_opening_load_by_hand_at_the_joint_below_the_anchor(build):
    structure = build()
    density, _ = load_forces.script_atmosphere(429.0)
    state = load_forces.script_state(35.0, 429.0, propellant=0.0)
    solution, info = load_forces.chute_case(structure, state, 1)

    force = 1.6 * 0.5 * density * 35.0**2 * 1.5 * np.pi / 4 * 1.2**2
    # nose gone; Upper tube (2 N + 6 N) stays above the joint at 0.4 m
    total = (2.0 + 4.0 + 3.0 + 4.0 + 1.5 + 6.0 + 6.0 + 2.4) / 9.81 + (1.476 - 0.892)
    below = total - 8.0 / 9.81
    n, _, _ = loads.internal_loads(solution, structure.joint_x)

    assert info["cord_force_n"] == pytest.approx(force)
    assert n[1] == pytest.approx(force * below / total)


def test_worst_rows_equal_a_brute_force_search_of_the_flight(build, flown):
    structure = build()
    _, flight = flown
    swept = load_sweep.sweep(structure, flight.states, points=2)
    rows = load_sweep.worst_rows(structure, "flight", flight.states, flight.t, swept)
    for row in rows:
        j = [joint.name for joint in structure.joints].index(row["joint"])
        values = {
            "tension": np.maximum(swept.n[:, j], 0),
            "compression": np.maximum(-swept.n[:, j], 0),
            "shear": np.abs(swept.v[:, j]),
            "moment": np.abs(swept.m[:, j]),
            "screw": swept.screw[:, j],
            "governing": swept.screw[:, j],
        }[row["load"]]
        i = int(np.argmax(values))
        if row["load"] == "governing":
            margin = structure.joints[j].allowable / values[i] - 1
            assert row["value"] == pytest.approx(margin)
        else:
            assert row["value"] == pytest.approx(values[i])
        if row["case"] or row["load"] == "governing":
            assert row["time_s"] == flight.t[i]
            assert row["thrust_n"] == flight.states[i].thrust


def test_tension_behind_the_thrust_point_falls_as_drag_grows(build):
    """Why the top-speed envelope does not bound the flight at Lower tube | Rings."""
    structure = build()
    tension = []
    for q in (2.0, 34000.0):
        state = FlightState(q=q, thrust=892.7, propellant=1.0)
        solution = load_forces.ascent_case(structure, state)
        tension.append(loads.internal_loads(solution, structure.joint_x)[0][3])
    assert tension[0] > tension[1] > 0


def test_a_negative_gust_is_refused_or_capped():
    used, _ = load_sweep.gust_alpha(np.array([5.0]), -10.0, np.array([False]))
    assert abs(used[0]) <= 15.0


def test_an_unknown_thrust_point_is_refused(build):
    with pytest.raises(ValueError):
        build(lambda tables: tables["motor"].update(thrust_at="front"))


def test_a_screwed_joint_without_a_bolt_circle_is_refused(build):
    with pytest.raises((KeyError, ValueError)):
        build(lambda tables: tables["joint"][1].pop("bolt_circle"))


def test_a_latch_with_an_allowable_gets_a_margin(build):
    structure = build(lambda tables: tables["joint"][0].update(screw_allowable=20.0))
    states = [FlightState(q=20000.0, alpha_deg=5.0, propellant=0.0)]
    rows = load_sweep.worst_rows(
        structure, "x", states, None, load_sweep.sweep(structure, states, points=2)
    )
    name = structure.joints[0].name
    assert any(row["joint"] == name and row["load"] == "governing" for row in rows)


def test_the_assumptions_print_when_every_sample_is_capped(build, flown):
    from utils.post_processing.load_report import print_assumptions

    structure = build()
    history, flight = flown
    capped = ~flight.on_rail
    everything = load_sweep.Flight(
        **(vars(flight) | {"capped": capped, "alpha_uncapped_deg": np.where(capped, 40.0, 0.0)})
    )
    print_assumptions(structure, everything, 100.0)
