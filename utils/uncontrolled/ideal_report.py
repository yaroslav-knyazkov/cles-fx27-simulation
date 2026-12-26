"""The command line, printout and files of runs/uncontrolled/ideal_mass.py and runs/uncontrolled/ideal_drag.py."""

import argparse

import numpy as np

from utils.flight import monte_carlo
from utils.uncontrolled import ideal_planar, idealize
from utils.case.load_case import add_model_option, airframe_mass, load_case, read_toml
from utils.output.results import run_folder, write_table

# kind -> (name of the value, unit, "heavier/draggier" word, opposite)
WORDS = {
    "mass": ("airframe mass without motor", "kg", "heavier", "lighter"),
    "drag": ("factor on c(M)", "-", "draggier", "less draggy"),
}


def main(kind: str, description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("case")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--percentile", type=float, default=100.0, help="100 = highest flight")
    add_model_option(parser)
    arguments = parser.parse_args()

    case = read_toml("cases", arguments.case)
    if "max_apogee" not in case:
        raise SystemExit(f"config/cases/{arguments.case}.toml has no max_apogee")
    ceiling = case["max_apogee"]
    scenario = load_case(arguments.case, arguments.model)
    if scenario["dynamics"] == "planar":
        ideal_planar.report(
            arguments.case, kind, WORDS[kind], scenario, ceiling, arguments.percentile
        )
        return
    mass = airframe_mass(arguments.case)
    name, unit, more, less = WORDS[kind]

    try:
        solution = idealize.solve(
            scenario, mass, kind, ceiling, arguments.samples, percentile=arguments.percentile
        )
    except idealize.Unreachable as problem:
        raise SystemExit(
            f"{arguments.case}: the {ceiling:.0f} m limit cannot be reached by {name}: {problem}"
        ) from None
    shift = idealize.seed_shift(solution, ceiling, scenario["seed"] + 1)

    current, ideal = solution["current"], solution["ideal"]
    before = monte_carlo.apogee_statistics(solution["before"])
    after = monte_carlo.apogee_statistics(solution["after"])
    if np.percentile(solution["before"], arguments.percentile) > ceiling:
        meaning = f"REQUIRED: the rocket must be at least this much {more}"
    else:
        meaning = f"NOT a requirement: it is below the limit, it could be this much {less}"

    row = {
        "case": arguments.case,
        "quantity": name,
        "current": current,
        "ideal": ideal,
        "change": ideal - current,
        "change_percent": 100 * (ideal / current - 1),
        "meaning": meaning,
        "shift_with_other_seed": shift,
        "ceiling_m": ceiling,
        "percentile": arguments.percentile,
        "samples": arguments.samples,
        "seed": scenario["seed"],
        **{f"before_{key}_m": value for key, value in before.items()},
        **{f"after_{key}_m": value for key, value in after.items()},
    }
    folder = run_folder(arguments.case, scenario["dynamics"], f"ideal_{kind}")
    suffix = "" if arguments.percentile == 100 else f"_p{arguments.percentile:g}"
    write_table(folder / f"result{suffix}.csv", [row])

    limit = "highest apogee" if not suffix else f"{arguments.percentile:g}th percentile"
    print(f"\n{arguments.case}: {name} so that the {limit} is at {ceiling:.0f} m")
    print(f"  current {current:.3f} {unit}, ideal {ideal:.3f} {unit}")
    print(f"  change {ideal - current:+.3f} {unit} ({row['change_percent']:+.1f} %)")
    print(f"  {meaning}")
    print(f"  with another seed the ideal value moves by about {shift:+.3f} {unit}")
    print(f"  {'apogee (m)':12s} {'before':>8s} {'after':>8s}")
    for key in before:
        print(f"  {key:12s} {before[key]:8.0f} {after[key]:8.0f}")
    print(f"wrote {folder}")
