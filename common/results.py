"""Where results go, and how they are written."""

import csv
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "output"


def run_folder(case: str, model: str, run: str) -> Path:
    """output/<case>/<model>/<run>/, created if needed."""
    folder = OUTPUT / case / model / run
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_csv(path: Path, columns: dict) -> None:
    """Columns of equal length (name -> values), e.g. {"t_s": t, "height_m": h}."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def write_table(path: Path, rows: list[dict]) -> None:
    """A small table, one dict per row, all with the same keys."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
