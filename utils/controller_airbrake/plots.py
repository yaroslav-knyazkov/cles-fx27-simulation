"""Figures of the brake area and controller runs."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from utils.output import plots


def area_over_time(path: Path, curve: dict, area: float, title: str) -> None:
    figure = Figure(figsize=(8, 4.5))
    axis = figure.subplots()
    for name, style in [("linearised", "-"), ("split", "--"), ("coupled", ":")]:
        axis.plot(curve["t_s"], curve[f"area_{name}_cm2"], style, label=name)
    axis.axhline(area, color="gray", linewidth=1, label=f"{area:.1f} cm²")
    split = np.array(curve["area_split_cm2"])
    finite = split[np.isfinite(split)]
    if finite.size:  # the requirement grows without bound near h_t: cut the axis
        axis.set_ylim(0.0, max(5.0 * finite[0], 2.0 * area, 1.0))
    axis.set_title(title)
    axis.set_xlabel("opening time after ignition (s)")
    axis.set_ylabel("required brake area A_b (cm²)")
    axis.grid(alpha=0.3)
    axis.legend()
    plots.save(figure, path)


def area_histogram(path: Path, needed: np.ndarray, summary: dict, title: str) -> None:
    names = {"median": "area_median_cm2", "99th": "area_p99_cm2", "used": "area_used_cm2"}
    lines = {label: summary[key] for label, key in names.items()}
    xlabel = "required brake area, split model (cm²)"
    plots.histogram(path, needed, lines, title, xlabel, "{:.1f} cm²", bins=30)


def controlled_flight(path: Path, flight: dict, target: float, title: str) -> None:
    """Height, speed, brake opening and predicted apogee over one flight."""
    t, true, aux = flight["t"], flight["true"], flight["aux"]
    figure = Figure(figsize=(9, 11))
    axes = figure.subplots(4, 1, sharex=True)
    axes[0].plot(t, true["h"], label="true")
    axes[0].plot(t, aux["estimated_height"], "--", label="estimated")
    axes[0].axhline(target, color="black", linewidth=1, label="target")
    axes[0].set_ylabel("height (m)")
    axes[1].plot(t, true["vz"], label="true")
    axes[1].plot(t, aux["estimated_speed"], "--", label="estimated")
    axes[1].set_ylabel("speed up (m/s)")
    axes[2].step(t, aux["control_command"], where="post", label="commanded")
    axes[2].plot(t, aux["airbrake_extension"], label="actual")
    axes[2].set_ylabel("extension")
    if flight["log"]:
        times = [row[0] for row in flight["log"]]
        axes[3].plot(times, flight["predicted"], label="predicted with the command")
    axes[3].axhline(target, color="black", linewidth=1, label="target")
    axes[3].axhline(flight["apogee_m"], color="gray", linestyle=":", label="apogee reached")
    axes[3].set_ylabel("apogee (m)")
    axes[3].set_xlabel("time after ignition (s)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(loc="best")
    axes[0].set_title(title)
    plots.save(figure, path, dpi=110)


def apogee_errors(path: Path, flights: list[dict], laws: list[str], title: str) -> None:
    """Apogee error of every law against the apogee the flight would have without control."""
    free = [f["none"]["apogee_m"] for f in flights]
    figure = Figure(figsize=(8, 3 * len(laws)))
    axes = figure.subplots(len(laws), 1, sharex=True, squeeze=False)[:, 0]
    for axis, law in zip(axes, laws, strict=True):
        axis.scatter(free, [f[law]["error_m"] for f in flights], s=8)
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_ylabel(f"{law}: apogee - target (m)")
        axis.grid(alpha=0.3)
    axes[0].set_title(title)
    axes[-1].set_xlabel("apogee without control (m)")
    plots.save(figure, path, dpi=110)
