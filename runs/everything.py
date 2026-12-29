"""Every simulation of every rocket, in the order they depend on each other.

Run from the project folder: python -m runs.everything --model planar [--cases cs1 eu1 ...]
Each step is one of the other runs, in its own process. What it prints goes to
output/logs/<model>/<step>.txt. A finished step is skipped the next time (delete its log to repeat
it); a failed step is reported and the rest goes on. 2D takes hours.
"""

import argparse

import rocket_physics

from utils.case.load_case import MODELS, read_toml
from utils.output.steps import run_step
from utils.paths import OUTPUT

CASES = ["cs1", "cs2a", "cs2b", "eu1", "eu2", "eu1b"]
BRAKES = ["one_set", "two_sets"]  # not decided yet, so the controller is flown with both
SAMPLES = {  # flights per study
    "point": {"flight": 500, "brake_area": 200, "controller": 200},
    "planar": {"flight": 200, "brake_area": 200, "controller": 50},
}


def steps(model: str, cases: list[str]) -> dict[str, list[str]]:
    """{name of the step (and of its log): the arguments of `python -m`}."""
    chosen, samples = ["--model", model], SAMPLES[model]
    todo = {}

    count = samples["flight"]
    for case in cases:
        run = ["runs.uncontrolled.flight", case, *chosen, "--samples", str(count)]
        todo[f"uncontrolled_{case}_{model}_{count}"] = run

    count = samples["brake_area"]
    for case in cases:
        run = ["runs.controller_airbrake.brake_area", case, *chosen, "--samples", str(count)]
        todo[f"brake_area_{case}_{model}_{count}"] = run

    count = samples["controller"]
    for case in cases:
        if case == "eu1b":  # the second motor option: sizing only
            continue
        run = ["runs.controller_airbrake.controller", case, *chosen, "--samples", str(count)]
        for brake in BRAKES:
            name = f"controller_{case}_{brake}_{model}_{count}"
            todo[name] = [*run, "--airbrake", brake, "--monte-carlo"]

    for case in cases:
        if "max_apogee" not in read_toml("cases", case):
            continue
        for kind in ["mass", "drag"]:
            for percentile in ["99", "100"]:
                run = [f"runs.uncontrolled.ideal_{kind}", case, *chosen, "--percentile", percentile]
                todo[f"ideal_{kind}_{case}_{model}_{percentile}"] = run

    todo[f"motor_sweep_{model}"] = ["runs.uncontrolled.motor_sweep", *chosen]
    return todo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--cases", nargs="+", default=CASES)
    arguments = parser.parse_args()

    print(f"library: {rocket_physics.__file__}", flush=True)
    todo = steps(arguments.model, arguments.cases)
    failed = []
    for number, (name, command) in enumerate(todo.items(), 1):
        outcome = run_step(command, OUTPUT / "logs" / arguments.model / f"{name}.txt")
        print(f"[{number}/{len(todo)}] {name}: {outcome}", flush=True)
        if outcome.startswith("FAILED"):
            failed.append(name)
    print(f"done, {len(failed)} failed: {failed}" if failed else "done, nothing failed")


if __name__ == "__main__":
    main()
