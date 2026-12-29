"""Task 2.1: the best gains of every rocket, and the pair that suits all of them best."""

from pathlib import Path

from utils.output.results import read_table

CLOSE = 1.10  # a cost within 10 % of the best one


def read_grid(paths: dict[str, Path]) -> dict[tuple, dict[tuple, dict]]:
    """(rocket, air brake, low factor) -> (k_p, k_d) -> row of tune_c2."""
    grid = {}
    for brake, path in paths.items():
        for row in read_table(path):
            if row["case"] == "all":  # the slow rockets would hardly count in this mean
                continue
            values = {key: float(value) for key, value in row.items() if key != "case"}
            study = (row["case"], brake, values["low_factor"])
            grid.setdefault(study, {})[values["k_p_factor"], values["k_d_factor_s"]] = values
    return grid


def _cost(row: dict) -> float:
    return row["J_m2"]


def common_rows(grid: dict) -> list[dict]:
    """One row per pair of gains, the best first: J over the best J of the study, its mean and its
    largest value over all studies."""
    rows = []
    for pair in next(iter(grid.values())):
        ratios = [_cost(study[pair]) / min(map(_cost, study.values())) for study in grid.values()]
        rows.append(
            {
                "k_p_factor": pair[0],
                "k_d_factor_s": pair[1],
                "mean_ratio": sum(ratios) / len(ratios),
                "worst_ratio": max(ratios),
            }
        )
    return sorted(rows, key=lambda row: row["mean_ratio"])


def best_rows(grid: dict) -> list[dict]:
    """The best pair of every study, how wide the minimum is, and the cost of the common pair."""
    chosen = common_rows(grid)[0]
    common = (chosen["k_p_factor"], chosen["k_d_factor_s"])
    rows = []
    for (case, brake, low_factor), study in grid.items():
        best = min(study.values(), key=_cost)
        close = {k_p for (k_p, _), row in study.items() if _cost(row) <= CLOSE * _cost(best)}
        rows.append(
            {
                "case": case,
                "airbrake": brake,
                "low_factor": low_factor,
                "flights": int(best["flights"]),
                "k_p_factor": best["k_p_factor"],
                "k_d_factor_s": best["k_d_factor_s"],
                "j_m2": _cost(best),
                "k_p_within_10_percent": f"{min(close):.0f} to {max(close):.0f}",
                "j_common_m2": _cost(study[common]),
                "e95_best_m": best["e95_m"],
                "e95_common_m": study[common]["e95_m"],
            }
        )
    return rows
