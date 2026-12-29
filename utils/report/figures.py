"""Figures of the report: PDF and PNG, white, serif font, 160 mm wide, no title."""

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from utils.report.document import REPORT

WIDTH = 160 / 25.4  # inches
STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
}
COLORS = ["#0072B2", "#D55E00", "#009E73"]  # can be told apart by colour-blind readers
LINES = ["-", "--", ":"]


def _save(figure: Figure, name: str) -> list[Path]:
    REPORT.mkdir(parents=True, exist_ok=True)
    paths = [REPORT / f"{name}.{kind}" for kind in ["pdf", "png"]]
    for path in paths:
        figure.savefig(path, dpi=300, facecolor="white")
    return paths


def _figure(height_mm: float) -> Figure:
    return Figure(figsize=(WIDTH, height_mm / 25.4), layout="constrained")


def controlled_flight(name: str, flights: dict[str, dict], target: float) -> list[Path]:
    """Altitude and petal opening over time of one flight under every law."""
    with matplotlib.rc_context(STYLE):
        figure = _figure(110)
        height, opening = figure.subplots(2, 1, sharex=True)
        for (law, flight), color, line in zip(flights.items(), COLORS, LINES, strict=True):
            height.plot(flight["t"], flight["true"]["h"], line, color=color, label=law)
            opening.plot(flight["t"], flight["aux"]["extension"], line, color=color, label=law)
        height.axhline(target, color="black", linewidth=0.8, linestyle="-.", label="target")
        height.set_ylabel("altitude (m)")
        opening.set_ylabel(r"petal opening $\delta$ (-)")
        opening.set_xlabel("time after ignition (s)")
        height.legend()
        return _save(figure, name)


def apogee_errors(name: str, errors: dict[str, dict[str, np.ndarray]]) -> list[Path]:
    """errors: rocket -> law -> errors (m) of the flights. One panel per rocket, each with its own
    scale. Box: the middle half of the flights; whiskers: 5 % to 95 %; dots: the others."""
    with matplotlib.rc_context(STYLE):
        figure = _figure(75)
        axes = figure.subplots(1, len(errors))
        for axis, (rocket, laws) in zip(axes, errors.items(), strict=True):
            axis.axhline(0.0, color="black", linewidth=0.8)
            boxes = axis.boxplot(
                list(laws.values()), tick_labels=list(laws), whis=(5, 95), widths=0.6,
                patch_artist=True, flierprops={"markersize": 2, "marker": "."},
                medianprops={"color": "black"},
            )  # fmt: skip
            for box, color in zip(boxes["boxes"], COLORS, strict=False):
                box.set(facecolor=color, alpha=0.6)
            axis.set_xlabel(rocket)
        axes[0].set_ylabel("apogee error (m)")
        return _save(figure, name)


def area_over_time(name: str, curves: dict[str, dict], areas: dict[str, float]) -> list[Path]:
    """curves: rocket -> columns of `sizing.area_curve`; areas: the air brakes drawn as lines."""
    with matplotlib.rc_context(STYLE):
        figure = _figure(120)
        axes = figure.subplots(2, 3).ravel()
        for axis, (rocket, curve) in zip(axes, curves.items(), strict=False):
            for model, color, line in zip(["linearised", "split", "coupled"], COLORS, LINES,
                                          strict=True):  # fmt: skip
                axis.plot(curve["t_s"], curve[f"area_{model}_cm2"], line, color=color, label=model)
            for (label, area), line in zip(areas.items(), ["-.", (0, (1, 3))], strict=True):
                axis.axhline(area, color="black", linewidth=0.8, linestyle=line, label=label)
            axis.set_ylim(0.0, 2.0 * max(areas.values()))
            axis.annotate(rocket, (0.05, 0.9), xycoords="axes fraction")
            axis.set_xlabel("opening time after ignition (s)")
            axis.set_ylabel(r"required area (cm$^2$)")
        axes[-1].axis("off")
        axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="center")
        return _save(figure, name)


def uncontrolled_apogees(name: str, rockets: dict[str, dict]) -> list[Path]:
    """rockets: name -> {apogees, target, limit or None}."""
    with matplotlib.rc_context(STYLE):
        figure = _figure(110)
        axes = figure.subplots(2, 3).ravel()
        for axis, (rocket, data) in zip(axes, rockets.items(), strict=False):
            axis.hist(data["apogees"], bins=25, color=COLORS[0], alpha=0.6)
            axis.axvline(data["target"], color=COLORS[1], linestyle="--", label="target")
            if data["limit"] is not None:
                axis.axvline(data["limit"], color="black", label="3000 m limit")
            axis.set_xlabel(f"apogee of {rocket} (m)")
            axis.set_ylabel("flights")
        axes[-1].axis("off")
        axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="center")
        return _save(figure, name)
