"""Tasks 2.4, 2.5 and 3.1: tables from the controlled flights of utils/report/flights.py."""

import numpy as np

from utils.controller_airbrake.controllers import PETAL_ANGLE
from utils.report import flights as fl
from utils.report.document import fixed, markdown_table, rocket_name


def rows(flown: dict, laws: list[str], **labels) -> list[dict]:
    """One row per law and group of flights (all / reachable)."""
    result = []
    for law in laws:
        for group, chosen in fl.groups(flown).items():
            picked = {name: values[chosen] for name, values in flown.items()}
            result.append(
                labels
                | {"law": law, "flights": group, "n": int(chosen.sum())}
                | fl.errors(picked[f"{law}_error_m"])
                | _costs(picked, law)
            )
    return result


def _costs(picked: dict, law: str) -> dict:
    def of(function, name: str) -> float:
        values = picked[f"{law}_{name}"]
        return float(function(values)) if values.size else np.nan

    return {
        "steps_per_call": of(np.mean, "steps_per_call"),
        "median_ms": of(np.median, "median_ms"),
        "worst_ms": of(np.max, "worst_ms"),
        "petal_movement_deg": of(np.mean, "petal_movement") * PETAL_ANGLE,
        "largest_petal_force_n": of(np.max, "largest_petal_force_n"),
        "flights_with_invalid_state": int((picked[f"{law}_invalid_calls"] > 0).sum()),
    }


def table(found: list[dict], shown: dict[str, tuple[str, int]], labels: dict[str, str]) -> str:
    """Markdown of `rows`. shown: column -> (heading with unit, decimals); labels: the text
    columns -> heading."""
    return markdown_table(
        [
            {
                heading: rocket_name(row[name]) if name == "case" else str(row[name])
                for name, heading in labels.items()
            }
            | {heading: fixed(row[name], digits) for name, (heading, digits) in shown.items()}
            for row in found
        ]
    )


def pick(found: list[dict], **wanted) -> list[dict]:
    return [row for row in found if all(row[name] == value for name, value in wanted.items())]
