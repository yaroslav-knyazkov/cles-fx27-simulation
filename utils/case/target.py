"""The target apogee of a case (`[target_apogee]` in config/cases/<name>.toml).

    rule = "fraction_of_uncontrolled_mean"   fraction * mean uncontrolled apogee (C'Space)
    rule = "fixed"                           height (m above ground), as imposed by EuRoC

The `max_apogee` of a case (3000 m at C'Space) limits the UNCONTROLLED flight, so it plays no part
here: CS2b gets 0.9 x 3350 = 3015 m. runs/uncontrolled/flight.py says how many uncontrolled
flights exceed it (`share_above_ceiling`).
"""

from utils.case.load_case import get, read_toml
from utils.output.results import read_table
from utils.paths import OUTPUT


def mean_uncontrolled_apogee(case_name: str, model: str) -> float:
    """From the summary that runs.uncontrolled.flight wrote."""
    path = OUTPUT / case_name / model / "uncontrolled" / "summary.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run `python -m runs.uncontrolled.flight {case_name}` first"
        )
    return float(read_table(path)[0]["mean_m"])


def target_from_rule(rule: dict, mean: float | None) -> float:
    if rule["rule"] == "fixed":
        return float(rule["height"])
    if rule["rule"] == "fraction_of_uncontrolled_mean":
        return float(rule["fraction"] * mean)
    raise ValueError(f"unknown target_apogee rule '{rule['rule']}'")


def target_apogee(case_name: str, model: str) -> float:
    """h_t (m above ground) of a case."""
    where = f"config/cases/{case_name}.toml"
    case = read_toml("cases", case_name)
    rule = get(case, "target_apogee", where)
    mean = None
    if rule["rule"] != "fixed":
        mean = mean_uncontrolled_apogee(case_name, model)
    return target_from_rule(rule, mean)
