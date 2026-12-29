"""Tasks 5.1 and 5.2: how well lift-off and burnout are detected, what the detection costs, and how
far off the filter is."""

import numpy as np

from utils.report import flights as fl
from utils.report import variants as vary

BURN_FACTORS = [1.0, 0.9, 0.95, 1.05, 1.1]
STARTS = {"burnout": "true burnout", "timer": "timer", "acceleration": "acceleration"}
RAW = {"detection": {"remove_gravity": False}}  # the reading of the accelerometer as it is
LAW = "C3"


def study(case: str, airbrake: str, samples: int, workers: int) -> dict:
    """{times: rows of the detections, costs: rows of the apogee errors, state: row of 5.2}."""
    plan = [{"burn_factor": f, "start": start} for f in BURN_FACTORS for start in STARTS]
    raw = [{"burn_factor": f, "detect_only": True} | RAW for f in BURN_FACTORS]
    arguments = fl.arguments(case, airbrake, fl.SELECTED)
    flown = vary.fly_variants(arguments, LAW, plan + raw, samples, workers)

    times, costs = [], []
    for k, factor in enumerate(BURN_FACTORS):
        first = len(STARTS) * k
        cost = {"case": case, "airbrake": airbrake, "burn_factor": factor}
        for j, start in enumerate(STARTS):
            found = fl.errors(vary.column(flown, first + j, "error_m"))
            cost |= {f"e95_{start}_m": found["e95_m"], f"mean_{start}_m": found["mean_error_m"]}
        costs.append(cost)
        for event, variant, detected, true in [
            ("lift-off", first + 1, "liftoff", "true_liftoff"),
            ("lift-off, without correction", len(plan) + k, "liftoff", "true_liftoff"),
            ("burnout, timer", first + 1, "timer", "true_burnout"),
            ("burnout, acceleration", first + 1, "acceleration", "true_burnout"),
            ("burnout, without correction", len(plan) + k, "acceleration", "true_burnout"),
        ]:
            late = vary.column(flown, variant, f"{detected}_s")
            late = late - vary.column(flown, variant, f"{true}_s")
            times.append({"case": case, "burn_factor": factor, "event": event} | time_row(late))
    return {"times": times, "costs": costs, "state": _state(case, airbrake, flown)}


def time_row(late: np.ndarray) -> dict:
    """late: detected minus true time of every flight (s), NaN if it was never detected."""
    seen = late[np.isfinite(late)]
    numbers = [seen.mean(), seen.min(), seen.max()] if seen.size else [np.nan] * 3
    return {
        "flights": late.size,
        **dict(zip(["mean_error_s", "earliest_s", "latest_s"], map(float, numbers), strict=True)),
        "too_early": int((seen < -1e-6).sum()),
        "never": int(late.size - seen.size),
    }


def _state(case: str, airbrake: str, flown) -> dict:
    """The filter in the plain flights (variant 0)."""
    row = {"case": case, "airbrake": airbrake, "flights": len(flown)}
    for name, unit in [("height", "m"), ("speed", "m_s")]:
        error = vary.column(flown, 0, f"{name}_error_max")
        row[f"{name}_std_{unit}"] = float(vary.column(flown, 0, f"{name}_std_max").max())
        row[f"{name}_error_p95_{unit}"] = float(np.percentile(error, 95))
        row[f"{name}_error_max_{unit}"] = float(error.max())
        rms = vary.column(flown, 0, f"{name}_error_rms")
        row[f"{name}_error_rms_{unit}"] = float(np.sqrt(np.mean(rms**2)))
    row["flights_with_invalid_state"] = int((vary.column(flown, 0, "invalid_calls") > 0).sum())
    return row
