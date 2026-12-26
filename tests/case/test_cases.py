"""Every case loads, validates and flies."""

import pytest
from rocket_physics import api

from utils.case.load_case import load_case
from utils.paths import CONFIG

CASES = sorted(path.stem for path in (CONFIG / "cases").glob("*.toml"))


@pytest.mark.parametrize("name", CASES)
def test_case_is_valid(name):
    api.validate(load_case(name))


@pytest.mark.parametrize("name", CASES)
def test_case_flies(name):
    scenario = load_case(name)
    scenario["integration"]["max_step"] = 0.05  # events only, not accuracy: keeps the tests fast
    result = api.run_simulation("flight", scenario)
    times = {event.kind: event.time for event in result.events.events}
    apogee_time = result.metrics["apogee_time"]
    assert times["burnout"] < apogee_time < times["ground_impact"]
    assert result.metrics["apogee_agl"] > 0


def test_missing_name_is_reported():
    with pytest.raises(FileNotFoundError, match="nothing.*cs1"):
        load_case("nothing")
