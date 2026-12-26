"""The options, the result row, the printout and the file of the ideal mass and ideal drag."""

import argparse

from utils.case.load_case import read_toml
from utils.output.command import case_parser
from utils.output.results import run_folder, write_table

# kind -> (name of the value, unit, "heavier/draggier" word, opposite)
WORDS = {
    "mass": ("airframe mass without motor", "kg", "heavier", "lighter"),
    "drag": ("factor on c(M)", "-", "draggier", "less draggy"),
}


def read_options(description: str) -> tuple[argparse.Namespace, float]:
    """(the command line options, the case's limit on the apogee in m above ground)."""
    parser = case_parser(description, samples=500)
    parser.add_argument("--percentile", type=float, default=100.0, help="100 = highest flight")
    options = parser.parse_args()
    case = read_toml("cases", options.case)
    if "max_apogee" not in case:
        raise SystemExit(f"config/cases/{options.case}.toml has no max_apogee")
    return options, case["max_apogee"]


def file_name(percentile: float) -> str:
    return "result.csv" if percentile == 100 else f"result_p{percentile:g}.csv"


def base_row(case: str, kind: str, current: float, ideal: float, too_high: bool) -> dict:
    """What the point-mass and the 2D answer have in common. too_high: at the current value."""
    name, _, more, less = WORDS[kind]
    if too_high:
        meaning = f"REQUIRED: the rocket must be at least this much {more}"
    else:
        meaning = f"NOT a requirement: it is below the limit, it could be this much {less}"
    return {
        "case": case,
        "quantity": name,
        "current": current,
        "ideal": ideal,
        "change": ideal - current,
        "change_percent": 100 * (ideal / current - 1),
        "meaning": meaning,
    }


def print_row(row: dict, kind: str) -> None:
    unit, limit = WORDS[kind][1], "highest apogee"
    if row["percentile"] != 100:
        limit = f"{row['percentile']:g}th percentile"
    print(f"\n{row['case']}: {row['quantity']} so that the {limit} is at {row['ceiling_m']:.0f} m")
    print(f"  current {row['current']:.3f} {unit}, ideal {row['ideal']:.3f} {unit}")
    print(f"  change {row['change']:+.3f} {unit} ({row['change_percent']:+.1f} %)")
    print(f"  {row['meaning']}")
    if "shift_with_other_seed" in row:  # point mass only
        shift = row["shift_with_other_seed"]
        print(f"  with another seed the ideal value moves by about {shift:+.3f} {unit}")
        print(f"  {'apogee (m)':12s} {'before':>8s} {'after':>8s}")
        for key in ["mean", "std", "min", "max", "p5", "p95", "p99"]:
            print(f"  {key:12s} {row[f'before_{key}_m']:8.0f} {row[f'after_{key}_m']:8.0f}")


def save(row: dict, kind: str, model: str) -> None:
    """Print the row and write output/<case>/<model>/ideal_<kind>/."""
    print_row(row, kind)
    folder = run_folder(row["case"], model, f"ideal_{kind}")
    write_table(folder / file_name(row["percentile"]), [row])
    print(f"wrote {folder}")
