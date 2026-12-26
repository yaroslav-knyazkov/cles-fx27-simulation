"""One step of runs/everything.py: another run in its own process, with a log."""

import subprocess
import sys
import time
from pathlib import Path

import rocket_physics

from utils.paths import ROOT

LAST_LINE = "STEP FINISHED"


def run_step(command: list[str], log: Path) -> str:
    """Run `python -m <command>` unless `log` says it was finished before; returns what happened."""
    if log.is_file() and LAST_LINE in log.read_text(encoding="utf-8", errors="replace"):
        return "already done"
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as file:
        file.write(f"python -m {' '.join(command)}\nlibrary: {rocket_physics.__file__}\n")
        file.flush()
        code = subprocess.call(
            [sys.executable, "-m", *command], stdout=file, stderr=subprocess.STDOUT, cwd=ROOT
        )
        file.write(f"{LAST_LINE}\n" if code == 0 else f"FAILED, exit code {code}\n")
    minutes = (time.perf_counter() - start) / 60
    return f"{'ok' if code == 0 else 'FAILED'}, {minutes:.1f} min"
