"""The target apogee of a case (`[target_apogee]` in config/cases/<name>.toml).

    rule = "fraction_of_uncontrolled_mean"   fraction * min(mean uncontrolled apogee, max_apogee)
    rule = "fixed"                           height (m above ground), as imposed by EuRoC

PROVISIONAL: capping the mean at the ceiling is our reading of the C'Space rule. Without it
CS2b would get 0.9 x 3350 = 3015 m, above the 3000 m ceiling; capped it is 2700 m, the value
in the report's introduction.
"""

import csv

from utils.case.load_case import get, read_toml
from utils.paths import OUTPUT


def mean_uncontrolled_apogee(case_name: str, model: str) -> float:
    """From the summary that runs.uncontrolled.flight wrote."""
    path = OUTPUT / case_name / model / "uncontrolled" / "summary.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run `python -m runs.uncontrolled.flight {case_name}` first"
        )
    with path.open(newline="") as file:
        return float(next(csv.DictReader(file))["mean_m"])


def target_from_rule(rule: dict, mean: float | None, ceiling: float | None) -> float:
    if rule["rule"] == "fixed":
        return float(rule["height"])
    if rule["rule"] == "fraction_of_uncontrolled_mean":
        base = mean if ceiling is None else min(mean, ceiling)
        return float(rule["fraction"] * base)
    raise ValueError(f"unknown target_apogee rule '{rule['rule']}'")


def target_apogee(case_name: str, model: str) -> float:
    """h_t (m above ground) of a case."""
    where = f"config/cases/{case_name}.toml"
    case = read_toml("cases", case_name)
    rule = get(case, "target_apogee", where)
    mean = None
    if rule["rule"] != "fixed":
        mean = mean_uncontrolled_apogee(case_name, model)
    return target_from_rule(rule, mean, case.get("max_apogee"))
