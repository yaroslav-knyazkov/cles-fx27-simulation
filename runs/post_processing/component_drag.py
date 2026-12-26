"""Drag of each part of a case's rocket: over one flight, over a Monte Carlo, and which part's
drag matters most for the apogee.

Run from the project folder: python -m runs.post_processing.component_drag cs1 [--samples N] [--workers N]
Writes output/<case>/<model>/component_drag/. The limits are those of utils/post_processing/component_drag.py:
drag up to apogee only, no interference between parts.
"""

import argparse

import numpy as np
from matplotlib.figure import Figure  # a Figure object writes the file and opens no window

from utils.flight import monte_carlo
from utils.post_processing import component_drag
from utils.case.load_case import airframe_mass, load_case
from utils.output.results import run_folder, write_csv, write_table

# One colour per part, the same in every figure (colour-blind safe).
COLORS = {
    "nose": "#0072B2",
    "forward_tube": "#56B4E9",
    "mid_transition": "#009E73",
    "aft_tube": "#F0E442",
    "tail_transition": "#D55E00",
    "fins": "#E69F00",
    "base": "#CC79A7",
    "launch_lug": "#000000",
    component_drag.UNASSIGNED: "#999999",
    component_drag.AIR_BRAKE: "#661100",
}
BASE_NOTE = (
    "Base drag is the coasting value, also during the burn. With the motor on it is lower, "
    "which can reorder base, fins and tail."
)
METRICS = {
    "peak_N": "peak drag (N)",
    "at_max_q_N": "drag at max q (N)",
    "impulse_Ns": "drag impulse to apogee (N s)",
}


def label(part: str, force=None) -> str:
    """The part's name in a figure; `force` marks an air brake that stayed closed."""
    if part == component_drag.AIR_BRAKE and force is not None and not np.any(force):
        return "air brake (closed, no drag)"
    if part == component_drag.UNASSIGNED:
        return "unassigned (flown - parts)"
    return part.replace("_", " ")


def stacked(axis, x, parts: dict, total, total_label: str) -> None:
    """Stacked area of the parts with the total on top. A part that goes negative (only the
    unassigned one can) cannot be stacked: it is drawn as its own line."""
    positive = {name: y for name, y in parts.items() if np.min(y) >= -1e-9}
    axis.stackplot(
        x,
        *positive.values(),
        labels=[label(name, y) for name, y in positive.items()],
        colors=[COLORS[name] for name in positive],
    )
    for name, y in parts.items():
        if name not in positive:
            axis.plot(x, y, "--", color=COLORS[name], label=label(name))
            axis.axhline(0.0, color="black", linewidth=0.5)
    axis.plot(x, total, color="black", linewidth=1.2, label=total_label)
    axis.set_xlim(x[0], x[-1])
    axis.grid(True, alpha=0.3)
    handles, labels = axis.get_legend_handles_labels()
    # Listed top to bottom as the areas are stacked.
    axis.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.01, 0.5))


def save(figure: Figure, path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=130)


def plot_over_time(path, drag: dict, title: str) -> None:
    figure = Figure(figsize=(10, 5))
    axis = figure.subplots()
    stacked(axis, drag["t"], drag["parts"], drag["drag"], "flight total")
    axis.set_title(title)
    axis.set_xlabel("time (s), lift-off to apogee")
    axis.set_ylabel("drag (N)")
    save(figure, path)


def plot_over_mach(path, mach, split: dict, cx, flown_mach: float, title: str) -> None:
    """c_i(M) stacked, over the Mach numbers of the table up to a little past the flight's."""
    end = min(mach[-1], max(1.2, 1.15 * flown_mach))
    fine = np.linspace(mach[0], end, 400)
    figure = Figure(figsize=(10, 5))
    axis = figure.subplots()
    parts = {name: np.interp(fine, mach, c) for name, c in split["parts"].items()}
    stacked(axis, fine, parts, np.interp(fine, mach, cx), "flown table")
    axis.axvline(flown_mach, color="black", linestyle=":", linewidth=1)
    axis.annotate(
        f"highest Mach flown {flown_mach:.2f}",
        (flown_mach, 0.02),
        xycoords=("data", "axes fraction"),
        rotation=90,
        va="bottom",
        ha="right",
        fontsize=8,
    )
    axis.set_title(title)
    axis.set_xlabel("Mach")
    axis.set_ylabel("drag coefficient at the reference area")
    save(figure, path)


def plot_ranking(path, rows: list[dict], title: str) -> None:
    figure = Figure(figsize=(9, 4.5))
    axis = figure.subplots()
    names = [row["part"] for row in rows]
    gains = [row["gain_minus_10_m"] for row in rows]
    bars = axis.barh([label(n) for n in names], gains, color=[COLORS[n] for n in names])
    axis.bar_label(bars, labels=[f"{gain:.1f} m" for gain in gains], padding=3)
    axis.invert_yaxis()
    axis.set_xlim(0.0, 1.15 * max(gains))
    axis.set_title(title)
    note = BASE_NOTE.replace(". With", ".\nWith")
    axis.set_xlabel(f"apogee gain (m) for 10 % less drag on this part alone\n\n{note}")
    axis.grid(True, axis="x", alpha=0.3)
    save(figure, path)


def ranking_rows(rows: list[dict]) -> list[dict]:
    """The ranking as written to ranking.csv: each row says which base drag it was made with."""
    return [{**row, "note": BASE_NOTE} for row in rows]


def percentiles(study: dict, metric: str) -> np.ndarray:
    """5, 50 and 95 % of each part (3 x parts) over the samples that flew."""
    return np.nanpercentile(study[metric], [5, 50, 95], axis=0)


def plot_monte_carlo(path, study: dict, title: str) -> None:
    names = study["parts"][:-1]  # the total would squash the parts: it is in each panel's title
    y = np.arange(len(names))
    figure = Figure(figsize=(13, 4.8))
    axes = figure.subplots(1, len(METRICS), sharey=True)
    for axis, (metric, text) in zip(axes, METRICS.items(), strict=True):
        low, middle, high = percentiles(study, metric)
        axis.barh(y, middle[:-1], color=[COLORS[n] for n in names])
        axis.errorbar(
            middle[:-1],
            y,
            xerr=[middle[:-1] - low[:-1], high[:-1] - middle[:-1]],
            fmt="none",
            color="black",
            capsize=3,
        )
        axis.set_title(f"total {middle[-1]:.0f} ({low[-1]:.0f} to {high[-1]:.0f})", fontsize=10)
        axis.set_xlabel(text)
        axis.grid(True, axis="x", alpha=0.3)
    largest = np.nanmax(study["peak_N"], axis=0)
    axes[0].set_yticks(y, [label(n, f) for n, f in zip(names, largest[:-1], strict=True)])
    axes[0].invert_yaxis()
    figure.suptitle(title)
    save(figure, path)


def summary_rows(drag: dict, study: dict) -> list[dict]:
    """One row per part and one for the total: nominal flight and Monte Carlo percentiles."""
    at_max_q = int(np.argmax(drag["dynamic_pressure"]))
    bands = {metric: percentiles(study, metric) for metric in METRICS}
    rows = []
    for column, name in enumerate(study["parts"]):
        total = name == "total"
        force = drag["drag"] if total else drag["parts"][name]
        row = {
            "part": name,
            "nominal_peak_N": float(force.max()),
            "nominal_at_max_q_N": float(force[at_max_q]),
            "nominal_impulse_Ns": component_drag.impulse(drag["t"], force),
        }
        # The friction / pressure split of the impulse; the unassigned part has none.
        for kind in ["friction", "pressure"]:
            if total:
                value = sum(component_drag.impulse(drag["t"], f) for f in drag[kind].values())
            elif name in drag[kind]:
                value = component_drag.impulse(drag["t"], drag[kind][name])
            else:
                value = ""
            row[f"nominal_{kind}_impulse_Ns"] = value
        for metric, band in bands.items():
            for percent, values in zip([5, 50, 95], band, strict=True):
                row[f"p{percent}_{metric}"] = float(values[column])
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(2, monte_carlo.WORKERS))
    arguments = parser.parse_args()
    if arguments.samples < 1:
        parser.error(f"--samples must be at least 1, got {arguments.samples}")
    case = arguments.case

    scenario = load_case(case)
    folder = run_folder(case, scenario["dynamics"], "component_drag")

    # The nominal flight, at the case's own step.
    short, result = monte_carlo.to_apogee(scenario, scenario["integration"]["max_step"])
    drag = component_drag.flight_drag(short, result)
    columns = {
        "t_s": drag["t"],
        "height_m": drag["height"],
        "mach": drag["mach"],
        "dynamic_pressure_Pa": drag["dynamic_pressure"],
        "drag_N": drag["drag"],
    }
    for name, force in drag["parts"].items():
        columns[f"{name}_N"] = force
        if name in drag["friction"]:
            columns[f"{name}_friction_N"] = drag["friction"][name]
            columns[f"{name}_pressure_N"] = drag["pressure"][name]
    write_csv(folder / "components.csv", columns)

    geometry, table_mach, table_cx = component_drag.flown_table(scenario)
    split = component_drag.split_table(geometry, table_mach, table_cx)
    ranking = component_drag.ranking(scenario)
    write_table(folder / "ranking.csv", ranking_rows(ranking))

    study = component_drag.monte_carlo_drag(
        scenario, airframe_mass(case), arguments.samples, workers=arguments.workers
    )
    failed = study["failed"]
    (folder / "failed.csv").unlink(missing_ok=True)
    if failed:
        print(f"WARNING: {len(failed)} of {arguments.samples} samples FAILED: {failed[0][1]}")
        write_table(folder / "failed.csv", [{"sample": i, "reason": r} for i, r in failed])
    if len(failed) == arguments.samples:
        raise RuntimeError("every Monte Carlo sample failed")
    rows = summary_rows(drag, study)
    write_table(folder / "summary.csv", rows)

    apogee = result.metrics["apogee_agl"]
    plot_over_time(folder / "drag_over_time.png", drag, f"{case}: drag by part, nominal flight")
    plot_over_mach(
        folder / "cx_against_mach.png",
        table_mach,
        split,
        table_cx,
        float(drag["mach"].max()),
        f"{case}: drag coefficient by part",
    )
    title = f"{case}: which part's drag matters (apogee {apogee:.0f} m)"
    plot_ranking(folder / "ranking.png", ranking, title)
    flew = arguments.samples - len(failed)
    plot_monte_carlo(
        folder / "monte_carlo.png",
        study,
        f"{case}: {flew} flights, bar = median, whisker = 5 to 95 %",
    )

    header = ["impulse Ns", "share", "-10% m", "+10% m", "nonlin %"]
    widths = [11, 8, 9, 9, 10]
    print(f"{'part':18s}" + "".join(f"{h:>{w}s}" for h, w in zip(header, widths, strict=True)))
    for row in ranking:
        print(
            f"{row['part']:18s}{row['drag_impulse_Ns']:11.1f}{row['drag_impulse_share']:8.1%}"
            f"{row['gain_minus_10_m']:9.2f}{row['change_plus_10_m']:9.2f}"
            f"{row['nonlinearity_percent']:10.1f}"
        )
    for row in rows:
        print(
            f"{row['part']:18s} peak {row['p50_peak_N']:6.1f} N "
            f"({row['p5_peak_N']:.1f}-{row['p95_peak_N']:.1f}), impulse "
            f"{row['p50_impulse_Ns']:6.0f} Ns "
            f"({row['p5_impulse_Ns']:.0f}-{row['p95_impulse_Ns']:.0f})"
        )
    print(f"note: {BASE_NOTE}")
    brake = drag["parts"].get(component_drag.AIR_BRAKE)
    if brake is not None and not np.any(brake):
        print("note: the air brake stayed closed in the nominal flight")
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
