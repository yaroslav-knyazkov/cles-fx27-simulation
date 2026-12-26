"""Apogee Monte Carlo, with the speed settings that are safe when only the apogee matters.

Two settings differ from the single flight of a case (max_step 0.01 s, flown to landing):
- max_step is larger (tests/uncontrolled/test_monte_carlo.py checks the apogee moves by less than 1 m):
  MC_MAX_STEP = 0.05 s for the C'Space rockets (checked: within 0.6 m up to 7 m/s wind);
  SWEEP_MAX_STEP = 0.02 s for the EuRoC motors, where 0.05 s is off by up to 12 m for the
  fast ones (0.02 s: within 0.7 m);
- the flight stops shortly after apogee (1.3 x the nominal apogee time + 5 s).
So the landing results of these flights are empty.

2D flights choose their own step and duration (utils/flight/planar.py). Sample i has the same draws in
both models, so a point-mass study and a 2D study can be compared flight by flight.

Scripts that call `run` must do it under `if __name__ == "__main__":` (Windows worker processes).
"""

import copy
import os
from concurrent.futures import ProcessPoolExecutor

# One BLAS thread per worker process, or the workers run out of memory.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from rocket_physics import api  # noqa: E402

from utils.flight import planar  # noqa: E402
from utils.case.uncertainty import add_uncertainties  # noqa: E402

MC_MAX_STEP = 0.05  # s
SWEEP_MAX_STEP = 0.02  # s
# Worker processes. More than 4 is hardly faster here (4 physical cores) and each one costs
# memory: with 7, a worker died on this 8 GB laptop when other programs were running.
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))


PLANAR_WORKERS = min(WORKERS, 2)  # 2D flights: less memory left on this laptop


def to_apogee(scenario: dict, max_step: float = MC_MAX_STEP):
    """The nominal flight up to past apogee: (scenario with that duration, its result)."""
    if scenario["dynamics"] == "planar":
        point = to_apogee(copy.deepcopy(scenario) | {"dynamics": "point"})[1]
        return planar.to_apogee(scenario, max_step, point.metrics["apogee_time"])
    short = copy.deepcopy(scenario)
    for duration in [40.0, 80.0, 160.0]:  # s; longer only if it is still climbing
        short["integration"] = {"max_step": max_step, "duration": duration}
        result = api.run_simulation("flight", short)
        if result.metrics["apogee_time"] < duration - 1.0:
            short["integration"]["duration"] = 1.3 * result.metrics["apogee_time"] + 5.0
            return short, result
    raise ValueError("apogee later than 160 s: raise the durations in utils/flight/monte_carlo.py")


def run(
    scenario: dict,
    airframe_mass: float,
    samples: int,
    workers: int = WORKERS,
    max_step: float = MC_MAX_STEP,
):
    """The library's MonteCarloResult. The scenario's seed fixes the sample set."""
    if scenario["dynamics"] == "planar":
        workers = min(workers, PLANAR_WORKERS)
    short, _ = to_apogee(scenario, max_step)
    result = api.run_monte_carlo(
        add_uncertainties(short, airframe_mass), samples=samples, workers=workers
    )
    if np.any(result.metrics["apogee_time"] > short["integration"]["duration"] - 0.1):
        raise RuntimeError("a sample is still climbing at the end of its flight")
    return result


def _apogee_of(job: tuple) -> float:
    dispersed, index = job
    planar.ignore_tail_first()
    sample = api.monte_carlo_sample(dispersed, index)
    result = api.run_simulation("flight", sample)
    if result.metrics["apogee_time"] > sample.integration.duration - 0.1:
        raise RuntimeError(f"sample {index} is still climbing at the end of its flight")
    return float(result.apogee_agl[0])


def apogees_of(
    scenario: dict, airframe_mass: float, indices, workers: int = PLANAR_WORKERS
) -> np.ndarray:
    """Apogee (m above ground) of the chosen samples only, the same flights as in `run`."""
    short, _ = to_apogee(scenario)
    dispersed = add_uncertainties(short, airframe_mass)
    jobs = [(dispersed, int(index)) for index in indices]
    if workers == 1:
        return np.array([_apogee_of(job) for job in jobs])
    with ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(_apogee_of, jobs)))


def apogees(result) -> np.ndarray:
    """Apogee above ground (m) of the samples that flew. Failed samples are reported."""
    if result.failed:
        print(f"WARNING: {len(result.failed)} of {result.samples} samples FAILED:")
        for failure in result.failed[:5]:
            print(f"  sample {failure.index}: {failure.reason}")
    values = result.metrics["apogee_agl"]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise RuntimeError("every Monte Carlo sample failed")
    return values


def apogee_statistics(values: np.ndarray) -> dict:
    """Summary of apogees (m above ground)."""
    p5, p95, p99 = np.percentile(values, [5, 95, 99])
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "p5": float(p5),
        "p95": float(p95),
        "p99": float(p99),
    }
