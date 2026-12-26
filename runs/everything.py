"""Every simulation of every rocket, in the order they depend on each other.

Run from the project folder: python -m runs.everything --model planar [--cases cs1 eu1 ...]
Each step is one of the other runs, in its own process. What it prints goes to
output/logs/<model>/<step>.txt. A finished step is skipped the next time (delete its log to repeat
it); a failed step is reported and the rest goes on. 2D takes hours.
"""

import argparse
import subprocess
import sys
import time

import rocket_physics

from common.load_case import MODELS, ROOT, read_toml
from common.results import OUTPUT

CASES = ["cs1", "cs2a", "cs2b", "eu1", "eu2", "eu1b"]
SAMPLES = {  # flights per study
    "point": {"uncontrolled": 500, "brake_area": 200, "controller": 200},
    "planar": {"uncontrolled": 200, "brake_area": 200, "controller": 50},
}
LAST_LINE = "STEP FINISHED"


def steps(model: str, cases: list[str]) -> list[list[str]]:
    """The arguments of `python -m` of every step."""
    samples = SAMPLES[model]
    chosen = ["--model", model]
    result = []
    for run in ["uncontrolled", "brake_area", "controller"]:
        for case in cases:
            if run == "controller" and case == "eu1b":  # the second motor option: sizing only
                continue
            step = [f"runs.{run}", case, *chosen, "--samples", str(samples[run])]
            result.append([*step, "--monte-carlo"] if run == "controller" else step)
    for case in cases:
        if "max_apogee" in read_toml("cases", case):
            for kind in ["mass", "drag"]:
                for percentile in ["99", "100"]:
                    result.append([f"runs.ideal_{kind}", case, *chosen, "--percentile", percentile])
    result.append(["runs.motor_sweep", *chosen])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--cases", nargs="+", default=CASES)
    arguments = parser.parse_args()
    folder = OUTPUT / "logs" / arguments.model
    folder.mkdir(parents=True, exist_ok=True)

    print(f"library: {rocket_physics.__file__}", flush=True)
    failed = []
    todo = steps(arguments.model, arguments.cases)
    for number, step in enumerate(todo, 1):
        name = "_".join([step[0].removeprefix("runs."), *(s for s in step[1:] if s[0] != "-")])
        log = folder / f"{name}.txt"
        if log.is_file() and LAST_LINE in log.read_text(encoding="utf-8", errors="replace"):
            print(f"[{number}/{len(todo)}] {name}: already done", flush=True)
            continue
        start = time.perf_counter()
        with log.open("w", encoding="utf-8") as file:
            file.write(f"python -m {' '.join(step)}\nlibrary: {rocket_physics.__file__}\n")
            file.flush()
            code = subprocess.call(
                [sys.executable, "-m", *step], stdout=file, stderr=subprocess.STDOUT, cwd=ROOT
            )
            file.write(f"{LAST_LINE}\n" if code == 0 else f"FAILED, exit code {code}\n")
        minutes = (time.perf_counter() - start) / 60
        print(
            f"[{number}/{len(todo)}] {name}: {'ok' if code == 0 else 'FAILED'}, {minutes:.1f} min",
            flush=True,
        )
        if code:
            failed.append(name)
    print(f"done, {len(failed)} failed: {failed}" if failed else "done, nothing failed")


if __name__ == "__main__":
    main()
