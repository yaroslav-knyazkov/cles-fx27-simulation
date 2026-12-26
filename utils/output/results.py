"""Where results go, and how they are written, read and printed."""

import csv
from pathlib import Path

from utils.paths import OUTPUT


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


def write_failures(folder: Path, failures: list[tuple[int, str]]) -> None:
    """failed.csv with (sample, reason), or no such file if every sample flew."""
    path = folder / "failed.csv"
    path.unlink(missing_ok=True)
    if failures:
        write_table(path, [{"sample": index, "reason": reason} for index, reason in failures])


def with_conditions(rows: list[dict], conditions: str) -> list[dict]:
    """The rows of a table, each saying what the result rests on."""
    return [{**row, "conditions": conditions} for row in rows]


def columns_with_conditions(columns: dict, conditions: str) -> dict:
    """The same for columns."""
    size = len(next(iter(columns.values())))
    return {**columns, "conditions": [conditions] * size}


def read_table(path: Path) -> list[dict]:
    """The rows of a CSV file, all values as text."""
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def print_values(values: dict, width: int = 28) -> None:
    """One line per value."""
    for name, value in values.items():
        text = f"{value:.3f}" if isinstance(value, float) else value
        print(f"{name:{width}s} {text}")


def print_table(rows: list[dict]) -> None:
    """The rows under their names, right-aligned."""
    print("  ".join(rows[0]))
    for row in rows:
        print("  ".join(f"{value!s:>{len(key)}}" for key, value in row.items()))
