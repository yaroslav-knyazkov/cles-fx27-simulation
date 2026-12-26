"""Figures of runs/post_processing/fin_sizing.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from utils.post_processing.conditions import stamp
from utils.post_processing.fin_search import Finalist, Problem, axis_values

# Colour-blind safe.
PRESENT, BEST = "#E69F00", "#0072B2"
MARKS = {  # failure -> (marker, label), drawn over the apogee map
    "margin_low": ("x", "margin too low"),
    "margin_high": ("+", "margin too high"),
    "incidence_low": ("s", "margin at incidence too low"),
    "damping_low": ("v", "damping too low"),
    "damping_high": ("^", "damping too high"),
    "flutter": ("o", "flutter margin too low"),
}
HOLLOW = ("o", "s")
COLUMNS = 3  # panels side by side in the map
DPI = 110


def plot_map(
    path: Path, problem: Problem, rows: list[dict], shown: dict[str, Finalist], conditions: str
) -> None:
    """Apogee and failed criteria over span and chord, one panel per variant."""
    settings = problem.settings
    on_grid = [r for r in rows if r["stage"] == "grid"]
    apogees = [r["apogee_agl_m"] for r in on_grid]
    figure = Figure(figsize=(15, 10))
    count = len(settings["variant"]) // COLUMNS + 1  # one more panel for the legend
    axes = list(figure.subplots(count, COLUMNS).flat)
    mesh = None
    for axis, variant in zip(axes, settings["variant"], strict=False):
        own = [r for r in on_grid if r["variant"] == variant["name"]]
        mesh = _map_panel(axis, settings, own, (min(apogees), max(apogees)))
        for name, colour, marker, size in [("present", PRESENT, "*", 18), ("best", "red", "D", 9)]:
            if name in shown and shown[name].line["variant"] == variant["name"]:
                axis.plot(
                    1000 * shown[name].line["root_chord_m"],
                    1000 * shown[name].line["semispan_m"],
                    marker,
                    color=colour,
                    markersize=size,
                    markeredgecolor="black",
                )
        sweep = f"{variant['sweep_deg']:g} deg" if "sweep_deg" in variant else "as present"
        axis.set_title(
            f"{variant['name']}: taper {variant['taper']:g}; sweep {sweep}; "
            f"t = {1000 * variant['thickness']:g} mm",
            fontsize=10,
        )
        axis.set_xlabel("root chord (mm)")
        axis.set_ylabel("semispan, root to tip (mm)")
    for axis in axes[len(settings["variant"]) :]:
        axis.set_axis_off()
    axes[-1].legend(handles=_map_legend(settings["criterion"]), loc="center", fontsize=11)
    figure.suptitle(
        f"{problem.case}: apogee and acceptance over fin span and chord "
        "(root trailing edge fixed)"
    )
    foot = stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 0.93, 0.97))
    bar = figure.add_axes((0.945, 0.1, 0.012, 0.8))
    figure.colorbar(mesh, cax=bar, label="apogee above ground (m), point mass, no wind")
    figure.savefig(path, dpi=DPI)


def _map_panel(axis, settings: dict, rows: list[dict], colour_range: tuple):
    """Apogee as colour, the margin limits as lines, every failed criterion as a mark."""
    spans = axis_values(settings["grid"]["semispan"])
    chords = axis_values(settings["grid"]["root_chord"])
    own = {(r["semispan_m"], r["root_chord_m"]): r for r in rows}
    limits = settings["criterion"]

    def table(key: str) -> np.ndarray:
        return np.array([[own[float(s), float(c)][key] for c in chords] for s in spans])

    mesh = axis.pcolormesh(
        1000 * _edges(chords),
        1000 * _edges(spans),
        table("apogee_agl_m"),
        vmin=colour_range[0],
        vmax=colour_range[1],
        cmap="viridis",
    )
    for key, limit, style, colour in [
        ("margin_min_cal", "min_static_margin_cal", "-", "red"),
        ("margin_max_cal", "max_static_margin_cal", "--", "red"),
        ("margin_incidence_min_cal", "min_incidence_margin_cal", "-", "magenta"),
    ]:
        values, level = table(key), limits[limit]
        if values.min() < level < values.max():
            lines = axis.contour(
                1000 * chords, 1000 * spans, values, [level], colors=colour, linestyles=style
            )
            axis.clabel(lines, fmt=f"{level:g} cal", fontsize=8)
    for failure, (marker, _) in MARKS.items():
        points = [(c, s) for (s, c), r in own.items() if failure in r["failed"].split()]
        if not points:
            continue
        x, y = 1000 * np.array(points).T
        style = {"color": "white", "s": 18}
        if marker in HOLLOW:
            style = {"facecolors": "none", "edgecolors": "white", "s": 70 if marker == "o" else 45}
        axis.scatter(x, y, marker=marker, linewidths=1.0, **style)
    return mesh


def _edges(values: np.ndarray) -> np.ndarray:
    """Cell edges of evenly spaced cell centres."""
    step = values[1] - values[0]
    return np.concatenate([values - step / 2, [values[-1] + step / 2]])


def _map_legend(limits: dict) -> list[Line2D]:
    low, high = limits["min_static_margin_cal"], limits["max_static_margin_cal"]
    incidence = (
        f"margin {limits['min_incidence_margin_cal']:g} cal at {limits['incidence_deg']:g} deg "
        "with body lift (min)"
    )
    return [
        Line2D([], [], color="red", label=f"margin {low:g} cal (min)"),
        Line2D([], [], color="red", ls="--", label=f"margin {high:g} cal (max)"),
        Line2D([], [], color="magenta", label=incidence),
        *(
            Line2D([], [], color="black", ls="", marker=mark, label=text, markerfacecolor="none")
            for mark, text in MARKS.values()
        ),
        Line2D([], [], color=PRESENT, ls="", marker="*", markersize=14, label="present fin"),
        Line2D([], [], color="red", ls="", marker="D", label="best fin"),
        Line2D([], [], ls="", label="no mark = passes the grid criteria"),
    ]


def plot_stability(
    path: Path, problem: Problem, shown: dict[str, Finalist], conditions: str
) -> None:
    """Static margin and damping over the flight, present and best fin."""
    limits = problem.settings["criterion"]
    degrees = f"{limits['incidence_deg']:g} deg"
    figure = Figure(figsize=(14, 6))
    margin, damping = figure.subplots(1, 2)
    for name, colour in [("present", PRESENT), ("best", BEST)]:
        if name not in shown:
            continue
        series = shown[name].analysis.series
        t = series["t_s"]
        margin.plot(t, series["margin_cal"], color=colour, label=f"{name}: zero incidence")
        text = f"{name}: at {degrees} with body lift"
        margin.plot(t, series["margin_incidence_cal"], color=colour, ls="-.", label=text)
        damping.plot(t, series["damping_ratio"], color=colour, label=name)
    lowest = limits["min_incidence_margin_cal"]
    margin.axhline(lowest, color="magenta", ls=":", lw=1.5, label=f"limit at {degrees}")
    for axis, keys, label in [
        (margin, ("min_static_margin_cal", "max_static_margin_cal"), "static margin (cal)"),
        (damping, ("min_damping_ratio", "max_damping_ratio"), "damping ratio (pitch moment alone)"),
    ]:
        for key in keys:
            axis.axhline(limits[key], color="red", ls="--", lw=1)
        axis.set_xlabel("time from ignition (s)")
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
        axis.grid(True, alpha=0.3)
        axis.legend()
    title = f"{problem.case}: static margin and damping, rail exit to apogee"
    _finish(figure, path, title, conditions)


def plot_planar(path: Path, problem: Problem, shown: dict[str, Finalist], conditions: str) -> None:
    """Angle of attack after a gust, present and best fin."""
    wind, limits = problem.settings["wind"], problem.settings["criterion"]
    figure = Figure(figsize=(14, 6))
    zoom, whole = figure.subplots(1, 2)
    for name, colour in [("present", PRESENT), ("best", BEST)]:
        if name not in shown:
            continue
        flight = shown[name].windy
        t = flight["t_s"] - flight["gust_time"]
        for axis in [zoom, whole]:
            axis.plot(t, flight["alpha_deg"], color=colour, label=name, lw=1.4)
    levels = [(wind["settle_angle_deg"], ":"), (limits["max_angle_of_attack_deg"], "--")]
    for axis in [zoom, whole]:
        for level, style in levels:
            for sign in (1, -1):
                axis.axhline(sign * level, color="red", ls=style, lw=1)
        axis.axvline(0.0, color="black", lw=0.6)
        axis.set_xlabel("time after the gust (s)")
        axis.set_ylabel("angle of attack in the pitch plane (deg)")
        axis.grid(True, alpha=0.3)
        axis.legend()
    zoom.set_xlim(-0.4, 4.0)
    zoom.set_title("after the rail")
    whole.set_title("to apogee (while faster than the speed cut-off)")
    title = (
        f"{problem.case}: planar 3DOF; headwind {wind['speed']:g} m/s and a {wind['gust']:g} m/s "
        f"gust at {wind['gust_height']:g} m"
    )
    _finish(figure, path, title, conditions)


def _finish(figure: Figure, path: Path, title: str, conditions: str) -> None:
    figure.suptitle(title)
    foot = stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 1, 0.96))
    figure.savefig(path, dpi=DPI)
