"""Remarks, tables, figures and printout of runs/post_processing/design_search.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from utils.output.results import (
    columns_with_conditions,
    with_conditions,
    write_csv,
    write_table,
)
from utils.post_processing import design_search
from utils.post_processing.conditions import stamp
from utils.post_processing.design_study import Choice, Problem

MASS_NOTE = "mass held constant"
LABELS = {
    "tail_length": "tail cone length (mm)",
    "tail_aft_diameter": "tail aft diameter (mm)",
    "nose_length": "nose length (mm)",
    "fin_semispan": "fin semispan (mm)",
    "fin_root_chord": "fin root chord (mm)",
    "fin_tip_chord": "fin tip chord (mm)",
    "fin_sweep_length": "fin sweep length (mm)",
    "fin_thickness": "fin thickness (mm)",
}
# Colour-blind safe.
PRESENT, BEST, AS_BUILT = "#999999", "#0072B2", "#E69F00"


# -- remarks: what the result rests on -----------------------------------------------------------


def remarks(problem: Problem, choice: Choice, mass_step: float, rate: float | None) -> list[str]:
    source = f", corrected to {problem.cfd.name}." if problem.cfd else ", no CFD data."
    lines = [
        f"Conditions: {problem.conditions}.",
        f"{MASS_NOTE} ({problem.mass:.3f} kg dry): longer or larger parts weigh more, not counted.",
        "Fin flutter is NOT checked.",
        "Bounds are proposals (config/design/bounds.toml), to be confirmed.",
        f"Drag: build-up without interference or flow separation{source}",
    ]
    if problem.cg is None:
        lines.append(
            "Centre of mass unknown (the cg_dry of load_case.py is a placeholder): fins are not "
            "searched and NO static margin is checked, also not for the nose and tail changes. "
            "Give --cg."
        )
    else:
        now = design_search.static_margin(problem.geometry, problem.geometry, problem.cg)
        lines.append(
            f"Centre of mass at lift-off {problem.cg} m from the nose tip (given): present static "
            f"margin {now:.2f} cal, minimum asked {problem.min_margin} cal."
        )
    if above_ceiling(problem):
        lines.append(
            f"REMARK: the present rocket already reaches {problem.base:.0f} m, above the "
            f"{problem.ceiling:.0f} m ceiling of this case. Gains below go further above it: they "
            "show what the shape is worth (to trade for brake or mass), not a design to fly."
        )
    for name in problem.outside:
        low, high = problem.bounds[name]
        lines.append(
            f"The present {name} = {problem.present[name]:g} m is outside its bounds {low:g} to "
            f"{high:g}."
        )
    lines.append(f"Searched together: {', '.join(choice.searched) or 'nothing'}.")
    lines += [f"Left out of the search: {name}: {why}." for name, why in choice.left_out.items()]
    if rate is not None:
        lines.append(
            f"Exchange rate: +{mass_step:g} kg dry mass changes the apogee by {rate:+.1f} m."
        )
    return lines


def above_ceiling(problem: Problem) -> bool:
    return problem.ceiling is not None and problem.base > problem.ceiling


# -- tables --------------------------------------------------------------------------------------


def write_tables(folder: Path, problem: Problem, tables: dict[str, list], curves: dict) -> None:
    """A CSV per table and cx.csv; every row says what it rests on."""
    for name, rows in tables.items():
        write_table(folder / f"{name}.csv", with_conditions(rows, problem.conditions))
    columns = curve_columns(problem, curves)
    write_csv(folder / "cx.csv", columns_with_conditions(columns, problem.conditions))


def impulse_rows(problem: Problem, impulses: dict[str, dict]) -> list[dict]:
    """components.csv: the drag impulse of every part, one column per design."""
    return [
        {
            "part": part,
            **{f"{label} (N s)": values[part] for label, values in impulses.items()},
            "dry_mass_held_kg": problem.mass,
        }
        for part in impulses["present"]
    ]


def curve_columns(problem: Problem, curves: dict) -> dict:
    """cx.csv: c(M), one column per design."""
    mach = curves["present"].mach
    return {
        "mach": mach,
        **{f"cx {label}": curve.cx for label, curve in curves.items()},
        "dry_mass_held_kg": np.full(mach.shape, problem.mass),
    }


# -- figures -------------------------------------------------------------------------------------


def plot_sweep(path: Path, problem: Problem, rows: list[dict], searched: list[str]) -> None:
    figure = Figure(figsize=(15, 8.5))
    axes = figure.subplots(2, 4)
    for axis in axes.flat[len(problem.bounds) :]:
        axis.set_visible(False)
    for axis, name in zip(axes.flat, problem.bounds, strict=False):
        _sweep_panel(axis, problem, name, [r for r in rows if r["variable"] == name])
        note = "" if name in searched else "\n(not searched)"
        if problem.margin is None and name.startswith("fin_"):
            note = "\n(not searched: centre of mass unknown)"
        axis.set_title(LABELS[name] + note, fontsize=10)
    for axis in axes[:, 0]:
        axis.set_ylabel("apogee change (m)")
    handles = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    foot = stamp(figure, problem.conditions)
    figure.legend(
        handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(0.5, foot), ncols=3
    )
    title = (
        f"{problem.case}: apogee change, one variable at a time "
        f"(present {problem.base:.0f} m; {MASS_NOTE})"
    )
    if above_ceiling(problem):
        title += f"\nalready above the {problem.ceiling:.0f} m ceiling"
    figure.suptitle(title)
    figure.tight_layout(rect=(0, foot + 0.04, 1, 1))
    figure.savefig(path, dpi=130)


def _sweep_panel(axis, problem: Problem, name: str, rows: list[dict]) -> None:
    """Apogee change over one variable; outside the bounds shaded, short margins crossed."""
    low, high = problem.bounds[name]
    x = np.array([1000 * r["value"] for r in rows])
    y = np.array([r["apogee_change_m"] for r in rows])
    axis.plot(x, y, "o-", color=BEST, markersize=4)
    axis.axhline(0.0, color="black", linewidth=0.5)
    here = 1000 * problem.present[name]
    axis.plot(here, 0.0, "*", color="black", markersize=12, label="present")
    for edge, far in [(low, x.min()), (high, x.max())]:
        limit = 1000 * edge
        if (far < limit and edge == low) or (far > limit and edge == high):
            axis.axvspan(far, limit, color=AS_BUILT, alpha=0.2, label="outside the bounds")
    if problem.margin is not None:
        short = [i for i, r in enumerate(rows) if problem.margin({name: r["value"]}) < 0]
        if short:
            cross = {"color": "#D55E00", "markersize": 9, "mew": 2}
            axis.plot(x[short], y[short], "x", label="static margin too small", **cross)
    axis.grid(True, alpha=0.3)
    axis.margins(y=0.15)


def plot_components(
    path: Path, problem: Problem, impulses: dict, curves: dict, flown_mach: float, gains: list
) -> None:
    """Drag impulse of every part, and c(M) as far as the present flight goes."""
    figure = Figure(figsize=(14, 6))
    bars, lines = figure.subplots(1, 2, width_ratios=[1.1, 1])
    colours = [PRESENT, BEST, AS_BUILT]
    names = list(next(iter(impulses.values())))
    height = 0.8 / len(impulses)
    for index, (label, values) in enumerate(impulses.items()):
        y = np.arange(len(names)) + (index - (len(impulses) - 1) / 2) * height
        drawn = bars.barh(y, [values[n] for n in names], height, color=colours[index], label=label)
        bars.bar_label(drawn, fmt="%.0f", padding=2, fontsize=8)
    bars.set_yticks(np.arange(len(names)), [n.replace("_", " ") for n in names])
    bars.invert_yaxis()
    bars.set_xlabel("drag impulse to apogee (N s)")
    bars.margins(x=0.1)
    bars.grid(True, axis="x", alpha=0.3)
    bars.legend(loc="lower right", fontsize=9)
    for index, (label, table) in enumerate(curves.items()):
        shown = table.mach <= flown_mach
        lines.plot(table.mach[shown], table.cx[shown], color=colours[index], label=label)
    lines.set_xlabel("Mach (up to the highest flown)")
    lines.set_ylabel("drag coefficient, whole rocket")
    lines.grid(True, alpha=0.3)
    lines.legend(fontsize=9)
    text = ", ".join(f"{gain:+.0f} m" for gain in gains)
    figure.suptitle(f"{problem.case}: drag by part, present and best shape ({text}; {MASS_NOTE})")
    foot = stamp(figure, problem.conditions)
    figure.tight_layout(rect=(0, foot, 1, 1))
    figure.savefig(path, dpi=130)


# -- printout ------------------------------------------------------------------------------------


def print_report(
    problem: Problem, choice: Choice, found: dict, summary: list[dict], lines: list[str]
) -> None:
    print(f"\n{problem.case}")
    for line in lines:
        print(f"  {line}")
    ordered = sorted(choice.gains.items(), key=lambda item: -item[1])
    text = ", ".join(f"{name} {gain:+.1f}" for name, gain in ordered)
    print(f"  one at a time, best gain in bounds (m): {text}")
    for row in summary:
        print(
            f"  {row['design']:36s} {row['apogee_agl_m']:8.1f} m {row['gain_m']:+7.1f} m"
            f"  x_cp {row['x_cp_m']:.3f} m"
        )
    for name in choice.searched:
        best = ", ".join(f"{result.values[name]:.4f}" for result in found.values())
        print(f"    {name:18s} {problem.present[name]:.4f} -> {best}")
