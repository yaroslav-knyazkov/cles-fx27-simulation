"""Flights in several worker processes.

Scripts that use this must do it under `if __name__ == "__main__":` (Windows worker processes).
"""

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor

# One BLAS thread per worker process, or the workers run out of memory.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Worker processes. More than 4 is hardly faster here (4 physical cores) and each one costs
# memory: with 7, a worker died on this 8 GB laptop when other programs were running.
# The environment variable SIM_WORKERS sets another number.
WORKERS = int(os.environ.get("SIM_WORKERS", max(1, min(4, (os.cpu_count() or 2) - 1))))
FEW_WORKERS = min(WORKERS, 2)  # for 2D and controlled flights: less memory left on this laptop


def run_jobs(function: Callable, jobs: Iterable, workers: int, chunksize: int = 1) -> list:
    """[function(job) for job in jobs], in order. One worker: in this process."""
    if workers == 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs, chunksize=chunksize))
