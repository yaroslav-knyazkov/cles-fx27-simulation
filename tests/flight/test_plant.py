"""The fast plant A against the library's flight, with the same sensors, noise and controller."""

import functools
import math

import numpy as np
import pytest
from rocket_physics import api
from rocket_physics.models.registry import ModelRegistry, register_builtin_adapters
from rocket_physics.simulations.flight import run_flight_from_scenario

from utils.case.atmosphere import IsaOffset, IsaOffsetConfig
from utils.case.load_case import airframe_mass, load_case, read_toml
from utils.case.uncertainty import add_uncertainties
from utils.controller_airbrake.loop import Loop
from utils.flight.brake import Petals, blunt_body_cb, largest_opening
from utils.flight.coast import flight_states
from utils.flight.plant import Plant

APOGEE = 0.01  # m, largest difference between the two


@functools.cache
def sample(case, index=3):
    """A Monte Carlo flight with noisy sensors: mass, thrust, drag, rail and wind all vary."""
    scenario = load_case(case, "point")
    settings = read_toml("controllers", "default")
    scenario["control"] = {
        "law": "open-loop",
        "sample_rate_hz": 10.0,
        "latency": 0.1,
        "accelerometer": settings["accelerometer"],
        "barometer": settings["barometer"],
    }
    scenario["integration"] = {"max_step": 0.05, "duration": 80.0}
    varied = add_uncertainties(scenario, airframe_mass(case))
    return api.monte_carlo_sample(varied, index).model_dump(mode="json")


def law(estimate):
    """Any law that depends on the estimate, so that a wrong estimate would show."""
    return 0.5 + 0.3 * math.sin(estimate.time) + 0.0004 * (estimate.speed - 100.0)


def library_flight(scenario, controller):
    registry = ModelRegistry()
    register_builtin_adapters(registry)
    return run_flight_from_scenario(api.validate(scenario), registry, controller=controller)


@pytest.mark.parametrize("case", ["cs1", "eu1"])
def test_uncontrolled_flight_is_the_library_s(case):
    scenario = sample(case)
    reference = library_flight(scenario, None)
    flight = Plant(scenario).fly()
    assert flight["apogee"] == pytest.approx(reference.apogee_agl[0], abs=APOGEE)
    # The library gives the time of the highest sample, at most half a step away.
    assert flight["apogee_time"] == pytest.approx(reference.metrics["apogee_time"], abs=0.025)
    assert flight["rail_exit_speed"] == pytest.approx(
        reference.metrics["rail_exit_speed"], abs=1e-4
    )


def test_controlled_flight_is_the_library_s():
    scenario = sample("cs1")
    reference = library_flight(scenario, law)
    loop = Loop(scenario, law, start_time=scenario["motor"]["burn_time"])
    flight = Plant(scenario).fly(loop)
    assert flight["apogee"] == pytest.approx(reference.apogee_agl[0], abs=APOGEE)

    size = flight["t"].size
    states = flight_states(reference, scenario)
    aux = {name: values[0][:size] for name, values in reference.trajectory.aux.items()}
    assert np.allclose(flight["t"], states["t"][:size], atol=1e-9)
    assert np.allclose(flight["h"], states["h"][:size], atol=APOGEE)
    assert np.allclose(loop.log["height"], aux["estimated_height"], atol=0.01)
    assert np.allclose(loop.log["speed"], aux["estimated_speed"], atol=0.01)
    assert np.allclose(flight["extension"], aux["airbrake_extension"], atol=1e-4)
    assert np.allclose(flight["command"], aux["control_command"], atol=1e-4)


def test_limit_of_the_opening():
    assert largest_opening(30e3, 36e3) == 1.0
    assert largest_opening(72e3, 36e3) == 0.5
    petals = Petals(max_rate=2.0, max_extension=1.0, q_limit=36e3)
    petals.command(0.0, 1.0, 72e3)
    assert petals.position(0.1, 72e3) == pytest.approx(0.2)  # still moving
    assert petals.position(1.0, 72e3) == 0.5  # held back
    petals.command(1.0, 0.0, 72e3)  # closes from where it is, not from fully open
    assert petals.position(1.1, 72e3) == pytest.approx(0.3)


def test_drag_of_a_blunt_body():
    # Check values of the task.
    assert blunt_body_cb(np.array([0.0, 0.71, 2.12])) == pytest.approx([0.97, 1.15, 1.55], abs=0.006)


def test_atmosphere_with_an_offset():
    heights = np.array([0.0, 3000.0, 11000.0, 15000.0, 25000.0])
    isa = api.list_models("atmosphere")
    isa = next(m for m in isa if m.name == "isa")
    reference = isa.factory(isa.config_model()).state(heights)
    same = IsaOffset(IsaOffsetConfig()).state(heights)
    warm = IsaOffset(IsaOffsetConfig(temperature_offset_k=10.0)).state(heights)
    for name in ["density", "ambient_pressure", "speed_of_sound"]:
        assert np.allclose(getattr(same, name), getattr(reference, name), rtol=1e-9)
    assert np.allclose(warm.ambient_temperature, reference.ambient_temperature + 10.0)
    assert warm.density[0] < reference.density[0]
    # Hydrostatic balance: dp/dh = -rho g.
    model = IsaOffset(IsaOffsetConfig(temperature_offset_k=10.0))
    step = model.state(np.array([4999.0, 5001.0])).ambient_pressure
    density = model.state(np.array([5000.0])).density[0]
    assert (step[1] - step[0]) / 2.0 == pytest.approx(-density * 9.80665, rel=1e-6)
