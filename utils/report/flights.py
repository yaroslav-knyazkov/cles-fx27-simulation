"""Controlled Monte Carlo flights of the report, kept in output/report/raw/ so that a table can be
made again without flying again."""

import csv
import hashlib
import json

import numpy as np

from utils.case.load_case import read_toml
from utils.case.target import target_apogee
from utils.controller_airbrake.closed_loop import monte_carlo_flights
from utils.output.results import write_csv
from utils.report.document import REPORT

BRAKES = ["one_set", "two_sets"]
LAWS = ["C1", "C2", "C3"]
PER_LAW = [
    "error_m", "petal_movement", "largest_petal_force_n", "speed_rms_m_s", "height_rms_m",
    "invalid_calls", "steps_per_call", "median_ms", "worst_ms",
]  # fmt: skip

# The setups of the sensitivity analysis: settings of config/controllers/ that change.
REFERENCE = {"drag": "split", "atmosphere": "flight", "wind": "flight"}
SETUPS = {
    "Reference": REFERENCE,
    "Drag": REFERENCE | {"drag": "linearised"},
    "Atmosphere": REFERENCE | {"atmosphere": "isa"},
    "Wind": REFERENCE | {"wind": "zero"},
}
SIMPLEST = {"drag": "linearised", "atmosphere": "isa", "wind": "zero"}
SELECTED = {"drag": "split", "atmosphere": "isa", "wind": "zero"}


def arguments(case: str, airbrake: str, setup: dict, controller: str = "default", **more) -> dict:
    """Those of `make_setup`."""
    return {
        "case_name": case, "controller_name": controller, "model": "point", "airbrake": airbrake,
        **setup, **more,
    }  # fmt: skip


def fly(options: dict, laws: list[str], samples: int, workers: int) -> dict:
    """Columns over the flights 0, 1, ...: none_error_m, full_error_m (fully open petals),
    the drawn inputs, and <law>_<value> for the values in PER_LAW."""
    # With the settings, so that flights with other gains or another rocket are not taken for these.
    used = [read_toml("controllers", options["controller_name"])]
    used += [read_toml("airbrakes", options["airbrake"]), read_toml("cases", options["case_name"])]
    used += [read_toml(kind + "s", used[-1][kind]) for kind in ["rocket", "motor"]]
    used += [target_apogee(options["case_name"], options["model"])]
    text = json.dumps([options, laws, samples, *used], sort_keys=True)
    key = hashlib.sha1(text.encode()).hexdigest()[:10]
    name = f"{options['case_name']}_{options['airbrake']}_{'-'.join(laws)}_{key}"
    path = REPORT / "raw" / f"{name}.csv"
    if not path.is_file():
        flights = monte_carlo_flights(options, laws, range(samples), workers)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".json").write_text(text, encoding="utf-8")
        write_csv(path, _columns(flights, laws))
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def _columns(flights: list[dict], laws: list[str]) -> dict:
    columns = {name: [f["inputs"][name] for f in flights] for name in flights[0]["inputs"]}
    free = [f["none"] for f in flights]
    columns["none_error_m"] = [f["error_m"] for f in free]
    columns["full_error_m"] = [
        f["apogee_full_brake_m"] - f["apogee_m"] + f["error_m"] for f in free
    ]
    for law in laws:
        for flight in flights:
            seconds = flight[law]["seconds"] or [np.nan]
            flight[law]["median_ms"] = float(np.median(seconds) * 1e3)
            flight[law]["worst_ms"] = float(np.max(seconds) * 1e3)
        for name in PER_LAW:
            columns[f"{law}_{name}"] = [f[law][name] for f in flights]
    return columns


def groups(flights: dict) -> dict[str, np.ndarray]:
    """Which flights count: all, and those that the petals can bring to the target."""
    reachable = (flights["none_error_m"] >= 0.0) & (flights["full_error_m"] <= 0.0)
    return {"all": np.ones(reachable.size, bool), "reachable": reachable}


def errors(error: np.ndarray) -> dict:
    """The criteria of the report."""
    if error.size == 0:
        return dict.fromkeys(["mean_error_m", "std_m", "e95_m"], np.nan)
    return {
        "mean_error_m": float(error.mean()),
        "std_m": float(error.std(ddof=1)) if error.size > 1 else np.nan,
        "e95_m": float(np.percentile(np.abs(error), 95)),
    }
