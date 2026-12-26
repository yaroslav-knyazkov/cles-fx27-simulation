"""Motor case lengths and the airframe that goes with a motor."""

import pytest
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.airframe import geometry
from utils.case.load_case import read_toml
from utils.paths import CONFIG

MOTORS = sorted(path.stem for path in (CONFIG / "motors").glob("*.toml"))


@pytest.mark.parametrize(
    ("name", "ork_length"),
    [("pro54-2060K570", 0.488), ("pro75-3419L645", 0.486), ("pro98-19318N3301", 1.239)],
)
def test_case_length_matches_openrocket(name, ork_length):
    assert read_toml("motors", name)["case_length"] == pytest.approx(ork_length, abs=0.001)


@pytest.mark.parametrize("name", MOTORS)
def test_airframe_of_every_motor_is_valid(name):
    VehicleGeometry.model_validate(geometry(read_toml("motors", name)))


@pytest.mark.parametrize("name", ["cs1", "cs2b"])
def test_airframe_function_reproduces_the_openrocket_rocket(name):
    case = read_toml("cases", name)
    built = geometry(read_toml("motors", case["motor"]))
    explicit = read_toml("rockets", case["rocket"])["geometry"]
    assert built.keys() == explicit.keys()
    assert built.pop("surface_roughness_m") == explicit["surface_roughness_m"]
    for part in built:
        for key, value in explicit[part].items():
            if isinstance(value, float):
                assert built[part][key] == pytest.approx(value, abs=0.001), f"{part}.{key}"
            else:
                assert built[part][key] == value, f"{part}.{key}"
