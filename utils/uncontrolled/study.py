"""Numbers of the uncontrolled study (runs/uncontrolled/flight.py)."""

from pathlib import Path

import numpy as np
from rocket_physics import api

from utils.case.target import target_from_rule
from utils.flight import monte_carlo
from utils.output.results import write_csv, write_failures


def nominal_metrics(scenario: dict) -> dict:
    """Of one flight without uncertainties, at full accuracy."""
    if scenario["dynamics"] == "planar":  # without a parachute: stop after the apogee
        return monte_carlo.to_apogee(scenario, max_step=0.01)[1].metrics
    return api.run_simulation("flight", scenario).metrics


def summary(case: dict, nominal: dict, flights, apogees: np.ndarray) -> dict:
    """Apogee statistics, the target that follows from them, and the share above the limits."""
    statistics = monte_carlo.apogee_statistics(apogees)
    target = target_from_rule(case["target_apogee"], statistics["mean"], case.get("max_apogee"))
    result = {
        "nominal_apogee_m": nominal["apogee_agl"],
        "nominal_rail_exit_m_s": nominal["rail_exit_speed"],
        **{f"{name}_m": value for name, value in statistics.items()},
        "target_apogee_m": target,
        "share_above_target": float((apogees > target).mean()),
    }
    if "max_apogee" in case:
        result["ceiling_m"] = case["max_apogee"]
        result["share_above_ceiling"] = float((apogees > case["max_apogee"]).mean())
    return result | {
        "samples": flights.samples,
        "failed": len(flights.failed),
        "seed": flights.seed,
    }


def write_samples(folder: Path, flights) -> None:
    """samples.csv (the draws and results of every flight) and failed.csv."""
    columns = {
        "apogee_agl_m": flights.metrics["apogee_agl"],
        "max_mach": flights.metrics["max_mach"],
        "rail_exit_speed_m_s": flights.metrics["rail_exit_speed"],
    }
    write_csv(folder / "samples.csv", {**flights.inputs, **columns})
    write_failures(folder, [(failure.index, failure.reason) for failure in flights.failed])
