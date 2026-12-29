"""Tables of the controller run: single flights, all Monte Carlo flights, Table 14 of the report."""

import numpy as np

from utils.controller_airbrake.controllers import PETAL_ANGLE

RESULTS = ["apogee_m", "error_m", "petal_movement", "speed_rms_m_s", "height_rms_m"]


def single_row(law: str, target: float, flight: dict) -> dict:
    return {"law": law, "target_m": target} | {name: flight[name] for name in RESULTS}


def flight_columns(flights: list[dict], laws: list[str]) -> dict:
    """monte_carlo.csv: one row per sample."""
    columns = {name: [f["inputs"][name] for f in flights] for name in flights[0]["inputs"]}
    for name in ["apogee_m", "apogee_full_brake_m"]:
        columns[f"none_{name}"] = [f["none"][name] for f in flights]
    for law in laws:
        for name in RESULTS:
            columns[f"{law}_{name}"] = [f[law][name] for f in flights]
    return columns


def table14(setup: dict, laws: list[str], flights: list[dict]) -> list[dict]:
    """Two rows per law: all flights, and those a brake can bring to the target."""
    target = setup["target"]
    free = np.array([f["none"]["apogee_m"] for f in flights])
    full = np.array([f["none"]["apogee_full_brake_m"] for f in flights])
    groups = {"all": np.ones(free.size, bool), "reachable": (free >= target) & (full <= target)}
    rows = []
    for law in ["none", *laws]:
        for name, chosen in groups.items():
            picked = [f[law] for f, keep in zip(flights, chosen, strict=True) if keep]
            rows.append(
                {
                    "setup": setup["plant"],
                    "airbrake": setup["airbrake"],
                    "law": law,
                    "flights": name,
                    "n": len(picked),
                    **_errors(np.array([p["error_m"] for p in picked])),
                    **_costs([] if law == "none" else picked),
                    "share_target_above_free": float((free < target).mean()),
                    "share_full_brake_not_enough": float((full > target).mean()),
                }
            )
    return rows


def _errors(error: np.ndarray) -> dict:
    some = error.size > 0
    return {
        "mean_error_m": float(error.mean()) if some else np.nan,
        "std_m": float(error.std(ddof=1)) if error.size > 1 else np.nan,
        "e95_m": float(np.percentile(np.abs(error), 95)) if some else np.nan,
        "largest_error_m":float(np.abs(error).max()) if some else np.nan,
        "within_30_m": float((np.abs(error) <= 30.0).mean()) if some else np.nan,
    }


def _costs(flights: list[dict]) -> dict:
    """Computing time and petal movement; NaN if there are no controlled flights."""

    def mean(name: str) -> float:
        return float(np.mean([f[name] for f in flights])) if flights else np.nan

    seconds = np.concatenate([f["seconds"] for f in flights]) if flights else np.array([np.nan])
    movement = mean("petal_movement")
    return {
        "median_ms": float(np.median(seconds) * 1e3),
        "worst_ms": float(np.max(seconds) * 1e3),
        "petal_movement": movement,
        "petal_movement_deg": movement * PETAL_ANGLE,
        "steps_per_call": mean("steps_per_call"),
        "speed_rms_m_s": mean("speed_rms_m_s"),
    }


def print_rows(rows: list[dict], digits: int = 3) -> None:
    for row in rows:
        values = (
            f"{key}={value:.{digits}g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in row.items()
        )
        print("  ".join(values))
