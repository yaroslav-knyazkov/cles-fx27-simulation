"""One row of each table of runs/post_processing/compare_models.py: point mass against 2D."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from utils.flight.monte_carlo import apogee_statistics
from utils.output import plots
from utils.output.results import read_table
from utils.paths import OUTPUT


def pair(case: str, *path: str) -> tuple[list[dict], list[dict]] | None:
    """(point mass, 2D) rows of one result file, or None if one is missing."""
    files = [OUTPUT.joinpath(case, model, *path) for model in ["point", "planar"]]
    if not all(file.is_file() for file in files):
        return None
    return read_table(files[0]), read_table(files[1])


def same_flights(case: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Apogees (point mass, 2D) of the flights both studies have: sample i has the same draws in
    both."""
    rows = pair(case, "uncontrolled", "samples.csv")
    if rows is None:
        return None
    count = min(len(rows[0]), len(rows[1]))

    def column(name: str) -> np.ndarray:
        return np.array([[float(row[name]) for row in part[:count]] for part in rows])

    drag = column("rocket.aero.params.cx")
    if not np.allclose(drag[0], drag[1]):
        raise ValueError(f"{case}: the two studies have different samples (seed?)")
    apogees = column("apogee_agl_m")
    flew = np.isfinite(apogees).all(axis=0)
    return apogees[0, flew], apogees[1, flew]


def apogee_row(case: str, point: np.ndarray, planar: np.ndarray) -> dict:
    row = {"case": case, "flights": point.size}
    for name, values in [("point", point), ("2d", planar)]:
        statistics = apogee_statistics(values)
        row |= {f"{key}_{name}_m": round(statistics[key]) for key in ["mean", "std", "p99", "max"]}
    shift = planar - point
    return row | {
        "mean_shift_m": round(float(shift.mean()), 1),
        "std_of_shift_m": round(float(shift.std(ddof=1)), 1),
        "lowest_shift_m": round(float(shift.min())),
        "highest_shift_m": round(float(shift.max())),
    }


def plot_apogees(path: Path, case: str, point: np.ndarray, planar: np.ndarray) -> None:
    figure = Figure(figsize=(6, 5))
    axis = figure.subplots()
    axis.scatter(point, planar, s=8)
    ends = [min(point.min(), planar.min()), max(point.max(), planar.max())]
    axis.plot(ends, ends, color="black", linewidth=1, label="equal")
    axis.set_xlabel("apogee, point mass (m)")
    axis.set_ylabel("apogee, 2D (m)")
    axis.set_title(f"{case}: the same {point.size} flights in both models")
    axis.legend()
    plots.save(figure, path)


def brake_area_rows(case: str) -> list[dict]:
    """One row, or none if a result is missing."""
    nominal, summary = (pair(case, "brake_area", f"{name}.csv") for name in ["table", "summary"])
    if nominal is None or summary is None:
        return []
    row = {"case": case}
    for i, name in enumerate(["point", "2d"]):
        split = next(r for r in nominal[i] if r["model"] == "split")
        row[f"nominal_{name}_cm2"] = round(float(split["area_cm2"]), 1)
        for key in ["p99", "max"]:
            row[f"{key}_{name}_cm2"] = round(float(summary[i][0][f"area_{key}_cm2"]), 1)
    return [row]


def controller_rows(case: str) -> list[dict]:
    """One row per control law, for the flights a brake can bring to the target."""
    rows = pair(case, "controller", "default_one_set_M1-D2-E1-W1", "table14.csv")
    if rows is None:
        return []
    result = []
    for law in ["C1", "C2", "C3"]:
        row = {"case": case, "law": law}
        for part, name in zip(rows, ["point", "2d"], strict=True):
            found = next(r for r in part if (r["law"], r["flights"]) == (law, "reachable"))
            row[f"flights_{name}"] = found["n"]
            for key in ["mean_error_m", "std_m", "largest_error_m"]:
                row[f"{key}_{name}"] = round(float(found[key]), 1)
            row[f"within_30_m_{name}"] = round(float(found["within_30_m"]), 3)
        result.append(row)
    return result


def ideal_rows(case: str) -> list[dict]:
    """One row per quantity (mass, drag) and limit."""
    result = []
    for kind in ["mass", "drag"]:
        for suffix, limit in [("_p99", "99th percentile"), ("", "highest flight")]:
            rows = pair(case, f"ideal_{kind}", f"result{suffix}.csv")
            if rows is None:
                continue
            point, planar = rows[0][0], rows[1][0]
            result.append(
                {
                    "case": case,
                    "kind": kind,
                    "limit": limit,
                    "current": round(float(point["current"]), 3),
                    "ideal_point": round(float(point["ideal"]), 3),
                    "ideal_2d": round(float(planar["ideal"]), 3),
                    "meaning_2d": planar["meaning"].split(":")[0],
                }
            )
    return result
