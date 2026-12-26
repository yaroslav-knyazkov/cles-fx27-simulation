"""Figures of the uncontrolled runs."""

from pathlib import Path

from matplotlib.figure import Figure

from utils.output import plots


def apogee_histogram(path: Path, apogees, summary: dict, title: str) -> None:
    names = {"mean": "mean_m", "target": "target_apogee_m", "ceiling": "ceiling_m"}
    lines = {label: summary[key] for label, key in names.items() if key in summary}
    xlabel = "apogee above ground (m)"
    plots.histogram(path, apogees, lines, title, xlabel, "{:.0f} m", bins=40, height=4)


def motor_ranking(path: Path, rows: list[dict], targets: list[float], model: str) -> None:
    """Apogee of every motor, with the Monte Carlo spread if there is one."""
    figure = Figure(figsize=(10, 8))
    axis = figure.subplots()
    labels = [f"{r['type']} {r['motor']}" for r in rows]
    heights = [r.get("mc_mean_m", r["apogee_m"]) for r in rows]
    spread = [r["mc_sigma_m"] for r in rows] if "mc_sigma_m" in rows[0] else None
    axis.barh(labels, heights, xerr=spread)
    axis.invert_yaxis()  # highest on top
    for target in targets:
        axis.axvline(target, color="black", linestyle="--")
    kind = "Monte Carlo mean and 1 sigma" if spread else "nominal"
    axis.set_xlabel(f"apogee above ground (m), {kind}")
    axis.set_title(f"EuRoC motor sweep ({model})")
    plots.save(figure, path)
