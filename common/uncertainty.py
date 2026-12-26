"""config/uncertainties.toml as the library's Monte Carlo dispersion fields."""

import copy
import math
import tomllib
from pathlib import Path

UNCERTAINTIES_FILE = Path(__file__).resolve().parent.parent / "config" / "uncertainties.toml"


def add_uncertainties(scenario: dict, airframe_mass: float) -> dict:
    """A copy of the scenario with a `dispersion` table.

    `airframe_mass` (kg, without motor) is what the mass uncertainty is a percentage of.
    """
    with UNCERTAINTIES_FILE.open("rb") as file:
        sigma = tomllib.load(file)
    result = copy.deepcopy(scenario)

    wind = result["environment"]["wind"]
    calm = wind["name"] == "zero" or (
        wind["name"] == "uniform" and wind["params"]["speed_m_s"] == 0.0
    )
    if not calm:
        raise NotImplementedError(
            "wind uncertainty around a non-zero mean wind is not supported "
            "(see config/uncertainties.toml)"
        )
    result["environment"]["wind"] = {
        "name": "uniform",
        "params": {"speed_m_s": 0.0, "direction_from_deg": 0.0},
    }
    top_speed = math.sqrt(6.0) * sigma["wind_component_m_s"]

    result["dispersion"] = {
        "fields": {
            # rocket.dry_mass includes the motor case, which is not uncertain here.
            "rocket.dry_mass": {
                "normal": [
                    result["rocket"]["dry_mass"],
                    sigma["airframe_mass_percent"] / 100 * airframe_mass,
                ]
            },
            "motor.thrust_curve.F": {"scale_normal": [sigma["thrust_percent"] / 100]},
            "rocket.aero.params.cx": {"scale_normal": [sigma["drag_percent"] / 100]},
            "site.rail_elevation": {
                "normal": [result["site"]["rail_elevation"], sigma["rail_elevation_deg"]]
            },
            "environment.wind.params.speed_m_s": {"uniform": [0.0, top_speed]},
            "environment.wind.params.direction_from_deg": {"uniform": [0.0, 360.0]},
        }
    }
    return result
