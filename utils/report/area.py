"""Task 3.3: the brake area that the flights of a rocket need, with the three drag models."""

import numpy as np

from utils.case.load_case import airframe_mass, load_case, read_toml
from utils.case.target import target_apogee
from utils.controller_airbrake import sizing_study
from utils.controller_airbrake.sizing import MODELS, required_area
from utils.output.results import read_table
from utils.report.document import fixed, markdown_table, rocket_name

C_B = 1.2  # the report's assumption
CHECK_FLIGHTS = 200
# cm^2, split, 99 %, computed independently before. CS2b (28.6) had 2.95 kg less then.
CHECK = {"cs1": 22.4, "cs2a": 30.1, "eu1": 40.6, "eu2": 69.4}


def size_case(
    case: str, samples: int, workers: int, flights: dict | None = None
) -> tuple[list[dict], dict]:
    """(one row per drag model, the areas of every flight). flights: areas from an earlier run."""
    rules = read_toml("cases", case)["airbrake_rules"]
    scenario = load_case(case, "point")
    target = target_apogee(case, "point")
    start = sizing_study.nominal_start(scenario, rules)
    if flights is None:
        # The area 0 only fills the column "apogee with this area", which is not used here.
        flights = sizing_study.fly_samples(
            scenario, airframe_mass(case), rules, target, samples, 0.0, C_B, start.mach_0, workers
        )
    rows = []
    for drag in start.drags(C_B):
        needed = flights[f"area_{drag.name}_cm2"]
        found = sizing_study.area_statistics(needed)
        rows.append(
            {
                "case": case,
                "model": drag.name,
                "target_m": target,
                "mach_0_nominal": start.mach_0,
                "flights": needed.size,
                "area_nominal_cm2": required_area(drag, start.state, target)[1],
                "area_p95_cm2": found["area_p95_cm2"],
                "area_p99_cm2": found["area_p99_cm2"],
                "unreachable_flights": int(np.isnan(needed).sum()),
                "flights_without_need": int((needed == 0.0).sum()),
            }
        )
    return rows, flights


def check_split(case: str, flights: dict) -> tuple[float, float]:
    """(99 % area of the first flights with the split model, the expected one or None)."""
    first = flights["area_split_cm2"][:CHECK_FLIGHTS]
    return sizing_study.area_statistics(first)["area_p99_cm2"], CHECK.get(case)


def table(rows: list[dict], column: str, digits: int = 1) -> str:
    """One quantity: rows are the drag models, columns the rockets."""
    cases = list(dict.fromkeys(row["case"] for row in rows))
    value = {(row["model"], row["case"]): row[column] for row in rows}
    return markdown_table(
        [
            {"Drag model": model}
            | {rocket_name(case): fixed(value[model, case], digits) for case in cases}
            for model in MODELS
        ]
    )


def groups(case: str, flights: dict) -> list[dict]:
    """The 99 % area of separate groups of CHECK_FLIGHTS flights: how much it varies."""
    rows = []
    for model in MODELS:
        needed = flights[f"area_{model}_cm2"]
        parts = np.split(needed, needed.size // CHECK_FLIGHTS)
        found = [sizing_study.area_statistics(part)["area_p99_cm2"] for part in parts]
        named = {f"group_{i}_cm2": value for i, value in enumerate(found, 1)}
        rows.append({"case": case, "model": model, **named})
    return rows


def read_flights(path) -> dict:
    """The areas that an earlier run stored."""
    rows = read_table(path)
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}
