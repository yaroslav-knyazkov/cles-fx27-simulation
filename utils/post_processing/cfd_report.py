"""Files, figures and printout of runs/post_processing/cfd_curves.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.flight import monte_carlo
from utils.output.results import (
    columns_with_conditions,
    with_conditions,
    write_csv,
    write_table,
)
from utils.post_processing import cfd_curves, cfd_methods
from utils.post_processing.cfd_study import EARLIER, PLOT_MACH, USUAL, MachChoice, Studied
from utils.post_processing.conditions import conditions as state_conditions
from utils.post_processing.conditions import stamp

# Colour-blind safe.
STYLES = {
    "truth": ("black", "-"),
    "ratio": ("#0072B2", "-"),
    "additive": ("#009E73", "--"),
    "linear": ("#D55E00", "-."),
    "quadratic": ("#CC79A7", ":"),
    "theory": ("#999999", "-"),
}
TITLES = {
    "level_factor": "level: theory x 1.15",
    "level_offset": "level: theory + 0.07",
    "slope": "slope: theory x (0.9 + 0.3 M)",
    "peak_earlier": "transonic rise 0.05 Mach earlier",
    "peak_later": "transonic rise 0.05 Mach later",
    "peak_higher": "peak higher by 0.12 at Mach 1.05",
    "bucket_rise08": "own shape: dip then rise at 0.8",
    "falling_then_rise": "own shape: falling then rise",
    "early_rise07": "own shape: early rise at 0.7",
    "gentle": "own shape: gentle rise",
}
SHOWN_MACH = 1.3  # the figures end here


# -- the methods on invented truths --------------------------------------------------------------


def write_methods(studied: Studied, rows: list[dict], sensitivity) -> None:
    folder, conditions = studied.folder, studied.conditions()
    write_table(folder / "methods.csv", with_conditions(rows, conditions))
    columns = {"mach": sensitivity.nodes, "metres_per_unit_cx": sensitivity.metres_per_cx}
    write_csv(
        folder / "apogee_sensitivity.csv", columns_with_conditions(columns, conditions)
    )
    title = f"{studied.case}: curves from synthetic points at Mach {USUAL}"
    plot_methods(folder / "methods.png", studied.theory, np.array(USUAL), title, conditions)


def plot_methods(path: Path, theory, points: np.ndarray, title: str, conditions: str) -> None:
    truths = cfd_methods.SYNTHETIC_TRUTHS
    figure = Figure(figsize=(20, 8.5))
    axes = figure.subplots(2, len(truths) // 2, sharex=True)
    for axis, (name, truth) in zip(axes.flat, truths.items(), strict=True):
        exact = truth(theory, PLOT_MACH)
        values = truth(theory, points)
        curves = {"truth": exact}
        for method in cfd_methods.METHODS:
            curves[method] = cfd_methods.reconstruct(method, points, values, theory, PLOT_MACH)
        for method, curve in curves.items():
            colour, style = STYLES[method]
            width = 2.2 if method == "truth" else 1.3
            axis.plot(PLOT_MACH, curve, style, color=colour, linewidth=width, label=method)
        axis.plot(points, values, "o", color="black", label="synthetic points (not CFD)")
        low, high = exact.min(), exact.max()
        # The quadratic may leave the picture far outside its points.
        axis.set_ylim(low - 0.25 * (high - low), high + 0.25 * (high - low))
        axis.set_title(TITLES[name], fontsize=10)
        axis.grid(True, alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel("Mach")
    for axis in axes[:, 0]:
        axis.set_ylabel("drag coefficient")
    foot = stamp(figure, conditions)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, foot), ncols=7)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, foot + 0.04, 1, 1))
    figure.savefig(path, dpi=130)


def print_methods(case: str, rows: list[dict], sensitivity) -> None:
    print(f"\n{case}: highest Mach node {sensitivity.nodes[-1]:.2f}")
    print(f"  {'method':10s} {'rms %':>7s} {'max % in':>9s} {'max % out':>10s} {'apogee m':>9s}")
    for method in cfd_methods.METHODS:
        own = [row for row in rows if row["method"] == method]
        print(
            f"  {method:10s} {np.mean([r['rms_error_percent'] for r in own]):7.2f}"
            f" {max(r['max_error_percent_inside'] for r in own):9.2f}"
            f" {max(r['max_error_percent_outside'] for r in own):10.2f}"
            f" {max(abs(r['apogee_error_m']) for r in own):9.1f}"
        )


# -- the choice of Mach numbers ------------------------------------------------------------------


def write_choice(choice: MachChoice) -> None:
    """The same two tables in the folder of every case."""
    table, flights = choice.table(), choice.flights()
    for studied in choice.studied:
        conditions = studied.conditions()
        write_table(studied.folder / "mach_choice.csv", with_conditions(table, conditions))
        write_table(studied.folder / "mach_choice_flown.csv", with_conditions(flights, conditions))
    print_choice(choice, table)


def print_choice(choice: MachChoice, table: list[dict]) -> None:
    cases = [studied.case for studied in choice.studied]
    print(f"\nsame Mach numbers for {choice.cases}; worst apogee error over invented truths, m:")
    for count in choice.sets:
        print(f"  {count} points, best flown")
        for row in [r for r in table if r["points"] == count][:5]:
            each = ", ".join(f"{c} {row[f'flown_worst_{c}_m']:.1f}" for c in cases)
            print(
                f"    {row['mach']}: flown {row['flown_worst_error_m']:.1f} ({each}); "
                f"estimated {row['estimated_worst_error_m']:.1f}, no cancelling "
                f"{row['estimated_without_cancelling_m']:.1f}"
            )
    for reference in (USUAL, EARLIER):
        if reference in choice.flown:
            print(f"  {reference}: flown {choice.worst(reference):.1f}")
    for count in choice.sets:
        best = choice.order(count)[0]
        case, truth, error = max(choice.errors(best), key=lambda item: abs(item[2]))
        print(f"  best {count} {best}: worst at {case} {truth} {error:+.1f} m")


# -- the curves of a CFD file --------------------------------------------------------------------


def curves_from_file(path: Path, studied: Studied) -> None:
    """Fit the theory to the points of a file, fly it, and write the curves."""
    scenario, folder = studied.scenario, studied.folder
    geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
    points = cfd_curves.read_points(path)
    correction = cfd_curves.fit(points, geometry)
    table = cfd_curves.curves(geometry, correction)

    short, result = monte_carlo.to_apogee(
        cfd_curves.fly_with(scenario, table), scenario["integration"]["max_step"]
    )
    history = api.flight_history(short, result)
    up = history.t <= result.metrics["apogee_time"]
    report = cfd_curves.flight_extrapolation(correction, history.t[up], history.mach[up])
    apogee = result.metrics["apogee_agl"]
    conditions = state_conditions(
        source=path, synthetic=points.synthetic, ceiling=studied.ceiling, base=apogee
    )

    columns = {
        "mach": table.mach,
        "cx": table.cx,
        **{f"cx_{name}": curve for name, curve in table.parts.items()},
        "extrapolated": table.extrapolated.astype(int),
    }
    write_csv(folder / "curves.csv", columns_with_conditions(columns, conditions))
    cfd_curves.write_mach_cx(folder / "cfd_mach_cx.csv", table, conditions)
    row = {
        "cfd_file": path.name,
        "apogee_agl_m": apogee,
        "mach_max": report["mach_max"],
        "time_share_extrapolated": report["time_share"],
        "extrapolated_mach_ranges": "; ".join(f"{a}-{b}" for a, b in report["ranges"]),
    }
    write_table(folder / "flight.csv", with_conditions([row], conditions))
    title = f"{studied.case}: c(M) from {path.name}\n(shaded: extrapolated, correction held)"
    plot_corrected(
        folder / "curves.png",
        geometry,
        points,
        correction,
        table,
        report["mach_max"],
        title,
        conditions,
    )
    print(
        f"  {path.name}: apogee {apogee:.0f} m, highest Mach {report['mach_max']:.2f}, "
        f"{report['time_share']:.0%} of the climb extrapolated, Mach ranges {report['ranges']}"
    )


def plot_corrected(
    path: Path, geometry, points, correction, table, flown_mach: float, title: str, conditions: str
) -> None:
    """Theory, the corrected curve and the points of the file."""
    theory = cfd_curves.curves(geometry, None, table.mach)
    shown = table.mach <= SHOWN_MACH
    figure = Figure(figsize=(9, 5.5))
    axis = figure.subplots()
    axis.plot(table.mach[shown], theory.cx[shown], color="#999999", label="theory (build-up)")
    axis.plot(table.mach[shown], table.cx[shown], color="#0072B2", label="corrected")
    if cfd_curves.TOTAL in points.parts:
        mach, cx = points.parts[cfd_curves.TOTAL]
        scale = points.reference_area / geometry.reference_area
        kind = "synthetic" if points.synthetic else "CFD"
        axis.plot(mach, scale * cx, "o", color="black", label=f"{kind} points (total)")
    for low, high in correction.extrapolated_ranges(table.mach[0], SHOWN_MACH):
        axis.axvspan(low, high, color="#E69F00", alpha=0.15)
    axis.axvline(flown_mach, color="black", linestyle=":", label="highest Mach flown")
    axis.set_title(title)
    axis.set_xlabel("Mach")
    axis.set_ylabel("drag coefficient")
    axis.set_xlim(table.mach[0], SHOWN_MACH)
    axis.grid(True, alpha=0.3)
    axis.legend()
    foot = stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 1, 1))
    figure.savefig(path, dpi=130)
