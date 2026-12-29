"""The 2D model: mass layout, lift above Mach 1, time step, and the flight itself."""

import math

import numpy as np
import pytest
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients

from utils.case import mass_layout, normal_force
from utils.flight import monte_carlo, planar
from utils.uncontrolled import ideal_planar
from utils.flight.coast import Coast, flight_states
from utils.case.load_case import airframe_mass, load_case, read_toml

CASES = ["cs1", "cs2a", "cs2b", "eu1", "eu1b", "eu2"]


def with_wind(scenario, speed, from_deg):
    scenario["environment"]["wind"] = {
        "name": "uniform",
        "params": {"speed_m_s": speed, "direction_from_deg": from_deg},
    }
    return scenario


# -- mass layout


@pytest.mark.parametrize("name", CASES)
def test_the_parts_add_up_to_the_dry_mass(name):
    case = read_toml("cases", name)
    rocket, motor = read_toml("rockets", case["rocket"]), read_toml("motors", case["motor"])
    model = mass_layout.mass_model(rocket, motor)
    # The parts of the .ork files, without the 2.95 kg that CS2b got later.
    added = 2.95 if name == "cs2b" else 0.0
    without = mass_layout.mass_model(rocket | {"dry_mass": rocket["dry_mass"] - added}, motor)
    assert without.scale == pytest.approx(1.0, abs=0.012)
    assert model.airframe(rocket["geometry"]).mass == pytest.approx(rocket["dry_mass"], rel=1e-12)


@pytest.mark.parametrize("name", CASES)
def test_fins_end_with_the_motor_tube_and_the_nozzle_is_behind_it(name):
    scenario = load_case(name)
    fins = scenario["rocket"]["geometry"]["fins"]
    end = mass_layout.body_end(scenario["rocket"]["geometry"])
    assert fins["station"] + fins["root_chord"] == pytest.approx(end, abs=1e-6)
    assert scenario["motor"]["nozzle_station"] == pytest.approx(end + 0.0127, abs=1e-9)


def test_combine_two_point_masses():
    part = mass_layout.Part
    both = mass_layout.combine([part("a", 1.0, 0.0, 0.0, 0.1), part("b", 3.0, 2.0, 0.0, 0.2)])
    assert (both.mass, both.cg, both.pitch) == pytest.approx((4.0, 1.5, 1 * 1.5**2 + 3 * 0.5**2))
    assert both.roll == pytest.approx(0.3)


def test_shell_of_constant_radius_is_a_hollow_cylinder():
    wall = {"thickness": 0.0025, "density": 1780.0}
    tube = mass_layout.shell("tube", 0.3, 0.85, lambda x: 0.04, wall)
    exact = mass_layout.cylinder("tube", tube.mass, 0.3, 0.85, 0.04, 0.0375)
    assert tube.mass == pytest.approx(1780 * math.pi * (0.04**2 - 0.0375**2) * 0.85)
    assert (tube.cg, tube.pitch, tube.roll) == pytest.approx(
        (exact.cg, exact.pitch, exact.roll), rel=1e-6
    )


def test_a_tangent_nose_ends_at_its_base_radius():
    radius = mass_layout.nose_radius(load_case("cs1")["rocket"]["geometry"]["nose"])
    assert radius(0.3) == pytest.approx(0.04)
    assert radius(0.0) == pytest.approx(0.0)


def test_unknown_layout_is_reported():
    geometry = load_case("cs1")["rocket"]["geometry"]
    with pytest.raises(KeyError, match="decreasing"):
        mass_layout.fixed_parts(geometry, "nothing", 0.488)


# -- lift


def test_lift_is_the_librarys_up_to_mach_1():
    geometry = load_case("eu1")["rocket"]["geometry"]
    table = normal_force.normal_force_table(geometry)
    mach = np.array(table["mach"])
    exact = normal_force_coefficients(VehicleGeometry.model_validate(geometry), mach)
    slow = mach <= 1.0
    np.testing.assert_allclose(np.array(table["c_n_alpha"])[slow], exact.c_z_alpha[slow])
    np.testing.assert_allclose(np.array(table["x_cp"])[slow], exact.x_cp[slow])


def test_supersonic_fin_slope_is_linear_theory():
    fins = VehicleGeometry.model_validate(load_case("eu1")["rocket"]["geometry"]).fins
    beta = math.sqrt(3.0)  # Mach 2; aspect ratio 2 * 0.1 / 0.1 = 2
    ratio = normal_force.supersonic_fin_ratio(fins, np.array([2.0]))[0]
    assert ratio * 2.0 / beta == pytest.approx(4.0 / beta * (1.0 - 1.0 / (2.0 * beta * 2.0)))


def test_lift_of_a_short_fin_is_continuous():
    fins = VehicleGeometry.model_validate(load_case("eu1")["rocket"]["geometry"]).fins
    fins = fins.model_copy(update={"semispan": fins.root_chord / 4})  # aspect ratio 0.5
    around = np.sqrt(1 + np.array([1.999, 2.001]) ** 2)  # beta AR = 1
    below, above = normal_force.supersonic_fin_ratio(fins, around)
    assert below == pytest.approx(above, abs=0.002) and above == pytest.approx(1.0, abs=0.002)


@pytest.mark.parametrize("name", CASES)
def test_every_rocket_is_stable(name):
    scenario = load_case(name)
    rocket, motor = scenario["rocket"], scenario["motor"]
    dry, fuel = rocket["dry_mass"], motor["propellant_mass"]
    full_cg = (dry * rocket["cg_dry"] + fuel * motor["propellant_station"]) / (dry + fuel)
    x_cp = np.array(rocket["rigid_body"]["normal_force_table"]["x_cp"])
    mach = np.array(rocket["rigid_body"]["normal_force_table"]["mach"])
    # A full motor and the top speed never come together: full up to Mach 1, empty up to the top.
    for cg, fastest in [(full_cg, 1.0), (rocket["cg_dry"], 2.4 if "eu1" in name else 1.0)]:
        margin = (x_cp[mach <= fastest] - cg) / rocket["reference_diameter"]
        assert margin.min() > 1.0


# -- flights


@pytest.fixture(scope="module")
def flight():
    """CS1 in 2D with a 5 m/s wind that is partly across the plane."""
    scenario = with_wind(load_case("cs1", "planar"), 5.0, 60.0)
    return monte_carlo.to_apogee(scenario)


def test_a_shorter_step_gives_the_same_apogee(flight):
    short, result = flight
    finer = short | {"integration": dict(short["integration"], max_step=0.006)}
    planar.ignore_tail_first()
    exact = api.run_simulation("flight", finer)
    assert result.apogee_agl[0] == pytest.approx(exact.apogee_agl[0], abs=0.5)


def test_the_coast_predictor_follows_the_2d_flight(flight):
    scenario, result = flight
    states = flight_states(result, scenario)
    k = int(np.searchsorted(states["t"], scenario["motor"]["burn_time"] + 1.0))
    predicted = Coast(scenario).apogee(states["h"][k], states["vx"][k], states["vz"][k])
    assert predicted == pytest.approx(result.apogee_agl[0], abs=3.0)


def test_without_wind_2d_and_point_mass_nearly_agree():
    point = monte_carlo.to_apogee(load_case("cs1", "point"))[1].apogee_agl[0]
    rotating = monte_carlo.to_apogee(load_case("cs1", "planar"))[1].apogee_agl[0]
    assert rotating == pytest.approx(point, rel=0.02)


def test_chosen_samples_are_those_of_the_full_study():
    scenario = load_case("cs1", "planar")
    mass = airframe_mass("cs1")
    full = monte_carlo.run(scenario, mass, 2, workers=1).metrics["apogee_agl"]
    chosen = monte_carlo.apogees_of(scenario, mass, [1], workers=1)
    np.testing.assert_allclose(chosen, full[[1]], atol=0.2)


def test_ideal_search_finds_the_root(monkeypatch):
    # A stand-in for the flights: 100 samples, 200 m lower for every kg.
    base = np.linspace(2000.0, 3400.0, 100)
    monkeypatch.setattr(
        monte_carlo, "apogees_of",
        lambda scenario, mass, chosen, workers: base[chosen] - 200.0 * (mass - 5.0),
    )
    solution = ideal_planar.solve(load_case("cs1"), 5.0, "mass", 3000.0, base, 6.0, 100.0)
    assert solution["ideal"] == pytest.approx(7.0, abs=0.01)
