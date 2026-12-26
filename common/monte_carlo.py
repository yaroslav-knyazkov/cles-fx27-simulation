"""Apogee Monte Carlo, with the speed settings that are safe when only the apogee matters.

Two settings differ from the single flight of a case (max_step 0.01 s, flown to landing):
- max_step is larger (tests/test_monte_carlo.py checks the apogee moves by less than 1 m):
  MC_MAX_STEP = 0.05 s for the C'Space rockets (checked: within 0.6 m up to 7 m/s wind);
  SWEEP_MAX_STEP = 0.02 s for the EuRoC motors, where 0.05 s is off by up to 12 m for the
  fast ones (0.02 s: within 0.7 m);
- the flight stops shortly after apogee (1.3 x the nominal apogee time + 5 s).
So the landing results of these flights are empty.

Scripts that call `run` must do it under `if __name__ == "__main__":` (Windows worker processes).
"""

import copy
import os

# One BLAS thread per worker process, or the workers run out of memory.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from rocket_physics import api  # noqa: E402

from common.uncertainty import add_uncertainties  # noqa: E402

MC_MAX_STEP = 0.05  # s
SWEEP_MAX_STEP = 0.02  # s
# Worker processes. More than 4 is hardly faster here (4 physical cores) and each one costs
# memory: with 7, a worker died on this 8 GB laptop when other programs were running.
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))


def to_apogee(scenario: dict, max_step: float = MC_MAX_STEP):
    """The nominal flight up to past apogee: (scenario with that duration, its result)."""
    short = copy.deepcopy(scenario)
    for duration in [40.0, 80.0, 160.0]:  # s; longer only if it is still climbing
        short["integration"] = {"max_step": max_step, "duration": duration}
        result = api.run_simulation("flight", short)
        if result.metrics["apogee_time"] < duration - 1.0:
            short["integration"]["duration"] = 1.3 * result.metrics["apogee_time"] + 5.0
            return short, result
    raise ValueError("apogee later than 160 s: raise the durations in common/monte_carlo.py")


def run(
    scenario: dict,
    airframe_mass: float,
    samples: int,
    workers: int = WORKERS,
    max_step: float = MC_MAX_STEP,
):
    """The library's MonteCarloResult. The scenario's seed fixes the sample set."""
    short, _ = to_apogee(scenario, max_step)
    return api.run_monte_carlo(
        add_uncertainties(short, airframe_mass), samples=samples, workers=workers
    )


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
