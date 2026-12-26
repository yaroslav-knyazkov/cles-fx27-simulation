"""Point mass against 2D, for every result that exists in both.

Run from the project folder: python -m runs.post_processing.compare_models
Writes output/comparison/: one table per simulation and a plot per rocket. It flies nothing.
"""

import csv

import matplotlib

matplotlib.use("Agg")  # write the file, open no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from utils.flight.monte_carlo import apogee_statistics  # noqa: E402
from utils.output.results import write_table  # noqa: E402
from utils.paths import OUTPUT  # noqa: E402
from runs.everything import CASES  # noqa: E402

FOLDER = OUTPUT / "comparison"


def read(case: str, model: str, *path: str) -> list[dict] | None:
    file_path = OUTPUT.joinpath(case, model, *path)
    if not file_path.is_file():
        return None
    with file_path.open(newline="") as file:
        return list(csv.DictReader(file))


def pair(case: str, *path: str) -> tuple[list[dict], list[dict]] | None:
    """(point mass, 2D) rows of one result file, or None if one is missing."""
    both = read(case, "point", *path), read(case, "planar", *path)
    return None if None in both else both


def uncontrolled(case: str) -> dict | None:
    """The flights both studies have, one by one: sample i has the same draws in both."""
    rows = pair(case, "uncontrolled", "samples.csv")
    if rows is None:
        return None
    count = min(len(rows[0]), len(rows[1]))
    point, planar = (np.array([float(r["apogee_agl_m"]) for r in part[:count]]) for part in rows)
    drag = "rocket.aero.params.cx"
    if not np.allclose([float(r[drag]) for r in rows[0][:count]],
                       [float(r[drag]) for r in rows[1][:count]]):
        raise ValueError(f"{case}: the two studies have different samples (seed?)")
    flew = np.isfinite(point) & np.isfinite(planar)
    point, planar = point[flew], planar[flew]
    shift = planar - point

    figure, axis = plt.subplots(figsize=(6, 5))
    axis.scatter(point, planar, s=8)
    ends = [min(point.min(), planar.min()), max(point.max(), planar.max())]
    axis.plot(ends, ends, color="black", linewidth=1, label="equal")
    axis.set_xlabel("apogee, point mass (m)")
    axis.set_ylabel("apogee, 2D (m)")
    axis.set_title(f"{case}: the same {flew.sum()} flights in both models")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FOLDER / f"apogee_{case}.png", dpi=120)
    plt.close(figure)

    row = {"case": case, "flights": int(flew.sum())}
    for name, values in [("point", point), ("2d", planar)]:
        statistics = apogee_statistics(values)
        row |= {f"{key}_{name}_m": round(statistics[key]) for key in ["mean", "std", "p99", "max"]}
    row |= {
        "mean_shift_m": round(float(shift.mean()), 1),
        "std_of_shift_m": round(float(shift.std(ddof=1)), 1),
        "lowest_shift_m": round(float(shift.min())),
        "highest_shift_m": round(float(shift.max())),
    }
    return row


def brake_area(case: str) -> dict | None:
    nominal, summary = pair(case, "brake_area", "table.csv"), pair(case, "brake_area", "summary.csv")
    if nominal is None or summary is None:
        return None
    row = {"case": case}
    for i, name in enumerate(["point", "2d"]):
        split = next(r for r in nominal[i] if r["model"] == "split")
        row[f"nominal_{name}_cm2"] = round(float(split["area_cm2"]), 1)
        for key in ["p99", "max"]:
            row[f"{key}_{name}_cm2"] = round(float(summary[i][0][f"area_{key}_cm2"]), 1)
    return row


def controller(case: str) -> list[dict]:
    rows = pair(case, "controller", "default_split", "table14.csv")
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


def ideal(case: str) -> list[dict]:
    result = []
    for kind in ["mass", "drag"]:
        for suffix, limit in [("_p99", "99th percentile"), ("", "highest flight")]:
            rows = pair(case, f"ideal_{kind}", f"result{suffix}.csv")
            if rows is not None:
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


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    tables = {
        "uncontrolled": [row for case in CASES if (row := uncontrolled(case))],
        "brake_area": [row for case in CASES if (row := brake_area(case))],
        "controller": [row for case in CASES for row in controller(case)],
        "ideal": [row for case in CASES for row in ideal(case)],
    }
    for name, rows in tables.items():
        print(f"\n{name}")
        if not rows:
            print("  nothing exists in both models yet")
            continue
        write_table(FOLDER / f"{name}.csv", rows)
        print("  ".join(rows[0]))
        for row in rows:
            print("  ".join(f"{value!s:>{len(key)}}" for key, value in row.items()))
    print(f"\nwrote {FOLDER}")


if __name__ == "__main__":
    main()
