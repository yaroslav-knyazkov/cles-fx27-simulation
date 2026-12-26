"""Which shape flies highest: one variable at a time, then a bounded search over those that matter.

Run from the project folder:
    python -m runs.post_processing.design_search cs1 [--cg 1.0] [--cfd points.csv] [--no-mass-rate]
--cg   centre of mass at lift-off, m from the nose tip, of the present shape. There is no default:
       without it the fins are not searched and no static margin is checked.
--cfd  CFD points (format: utils/post_processing/cfd_curves.py); the drag build-up is corrected to them.
Bounds: config/design/bounds.toml (proposals). Writes output/<case>/<model>/design_search/; with
--cg, --cfd or other --bounds the folder name says so, and default results are not overwritten.
MASS IS HELD CONSTANT and fin flutter is not checked; the other limits: utils/post_processing/design_search.py.
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # a Figure object writes the file and opens no window
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.flight import monte_carlo
from utils.post_processing import cfd_curves, design_search
from utils.case.load_case import load_case, read_toml
from utils.output.results import run_folder, write_csv, write_table

FINE_STEP = 0.01  # s, the flight step of a case: every reported result is flown with it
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
SEARCHES = {
    "within_bounds": "best within the bounds",
    "as_built_limits": "best, present values also allowed",
}


def plot_sweep(path, rows, present, bounds, searched, margin, title, conditions) -> None:
    figure = Figure(figsize=(15, 8.5))
    axes = figure.subplots(2, 4)
    for axis in axes.flat[len(bounds) :]:
        axis.set_visible(False)
    for axis, (name, (low, high)) in zip(axes.flat, bounds.items(), strict=False):
        own = [r for r in rows if r["variable"] == name]
        x = np.array([1000 * r["value"] for r in own])
        y = np.array([r["apogee_change_m"] for r in own])
        axis.plot(x, y, "o-", color=BEST, markersize=4)
        axis.axhline(0.0, color="black", linewidth=0.5)
        axis.plot(1000 * present[name], 0.0, "*", color="black", markersize=12, label="present")
        for edge, far in [(low, x.min()), (high, x.max())]:
            limit = 1000 * edge
            if (far < limit and edge == low) or (far > limit and edge == high):
                axis.axvspan(far, limit, color=AS_BUILT, alpha=0.2, label="outside the bounds")
        if margin is not None:
            short = [i for i, r in enumerate(own) if margin({name: r["value"]}) < 0]
            if short:
                cross = {"color": "#D55E00", "markersize": 9, "mew": 2}
                axis.plot(x[short], y[short], "x", label="static margin too small", **cross)
        note = "" if name in searched else "\n(not searched)"
        if margin is None and name.startswith("fin_"):
            note = "\n(not searched: centre of mass unknown)"
        axis.set_title(LABELS[name] + note, fontsize=10)
        axis.grid(True, alpha=0.3)
        axis.margins(y=0.15)
    for axis in axes[:, 0]:
        axis.set_ylabel("apogee change (m)")
    handles = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    foot = cfd_curves.stamp(figure, conditions)
    figure.legend(
        handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(0.5, foot), ncols=3
    )
    figure.suptitle(title)
    figure.tight_layout(rect=(0, foot + 0.04, 1, 1))
    figure.savefig(path, dpi=130)


def plot_components(path, impulses, curves, flown_mach, title, conditions) -> None:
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
    figure.suptitle(title)
    foot = cfd_curves.stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 1, 1))
    figure.savefig(path, dpi=130)


def study(case: str, arguments: argparse.Namespace) -> None:
    scenario = load_case(case)
    case_file = read_toml("cases", case)
    motor = read_toml("motors", case_file["motor"])
    settings = design_search.load_settings(arguments.bounds)
    options = settings["search"]
    geometry = scenario["rocket"]["geometry"]
    present = design_search.design_values(geometry)
    bounds = design_search.resolve_bounds(settings, geometry, motor["diameter"])
    cg = arguments.cg
    name = design_search.run_name(cg, arguments.cfd, arguments.bounds)
    folder = run_folder(case, scenario["dynamics"], name)
    mass = scenario["rocket"]["dry_mass"]

    correction, points = None, None
    if arguments.cfd:
        points = cfd_curves.read_points(arguments.cfd)
        correction = cfd_curves.fit(points, VehicleGeometry.model_validate(geometry))

    def build(values):
        return design_search.design_scenario(scenario, values, correction)

    heights: dict[tuple, float] = {}

    def height(values):
        key = tuple(values.values())
        if key not in heights:
            heights[key] = design_search.apogee(build(values), options["max_step"])
        return heights[key]

    margin, minimum = None, None
    if cg is not None:
        minimum = settings["constraints"]["min_static_margin_cal"]

        def margin(change):
            shape = design_search.with_design(geometry, {**present, **change})
            return design_search.static_margin(shape, geometry, cg) - minimum

    base = design_search.apogee(build(present), FINE_STEP)
    ceiling = case_file.get("max_apogee")
    conditions = cfd_curves.conditions(
        cg=cg,
        min_margin=minimum,
        source=arguments.cfd,
        synthetic=points is not None and points.synthetic,
        ceiling=ceiling,
        base=base,
        extra=("fin flutter NOT checked",),
    )

    def stated(rows: list[dict]) -> list[dict]:
        return [{**row, "conditions": conditions} for row in rows]

    remarks = [
        f"Conditions: {conditions}.",
        f"{MASS_NOTE} ({mass:.3f} kg dry): longer or larger parts weigh more, not counted.",
        "Fin flutter is NOT checked.",
        "Bounds are proposals (config/design/bounds.toml), to be confirmed.",
        "Drag: build-up without interference or flow separation"
        + (f", corrected to {arguments.cfd.name}." if arguments.cfd else ", no CFD data."),
    ]
    if cg is None:
        remarks.append(
            "Centre of mass unknown (the cg_dry of load_case.py is a placeholder): fins are not "
            "searched and NO static margin is checked, also not for the nose and tail changes. "
            "Give --cg."
        )
    else:
        now = design_search.static_margin(geometry, geometry, cg)
        remarks.append(
            f"Centre of mass at lift-off {cg} m from the nose tip (given): present static "
            f"margin {now:.2f} cal, minimum asked {minimum} cal."
        )
    if ceiling is not None and base > ceiling:
        remarks.append(
            f"REMARK: the present rocket already reaches {base:.0f} m, above the {ceiling:.0f} m "
            "ceiling of this case. Gains below go further above it: they show what the shape is "
            "worth (to trade for brake or mass), not a design to fly."
        )
    outside = [n for n, (low, high) in bounds.items() if not low - 1e-9 <= present[n] <= high + 1e-9]
    for name in outside:
        low, high = bounds[name]
        remarks.append(
            f"The present {name} = {present[name]:g} m is outside its bounds {low:g} to {high:g}."
        )

    rows = design_search.sweep(height, present, bounds, options["sweep_points"])
    for row in rows:
        row["static_margin_cal"] = (
            ""
            if cg is None
            else design_search.static_margin(
                design_search.with_design(geometry, {row["variable"]: row["value"]}), geometry, cg
            )
        )
        row["dry_mass_held_kg"] = mass
    write_table(folder / "sweep.csv", stated(rows))

    allowed = design_search.searchable(bounds, cg)
    gains, best_value = {}, {}
    for name in allowed:
        own = [r for r in rows if r["variable"] == name and r["within_bounds"]]
        top = max(own, key=lambda r: r["apogee_change_m"])
        gains[name], best_value[name] = top["apogee_change_m"], top["value"]
    searched, left_out = design_search.select_variables(
        bounds, allowed, gains, outside, options["min_gain_m"], options["max_variables"]
    )
    if margin is not None:
        for name in set(left_out) & set(gains):
            if margin({name: best_value[name]}) < 0:
                left_out[name] += "; that value is short of the static margin"
    remarks.append(f"Searched together: {', '.join(searched) or 'nothing'}.")
    remarks += [f"Left out of the search: {name}: {why}." for name, why in left_out.items()]

    plot_sweep(
        folder / "sweep.png",
        rows,
        present,
        bounds,
        searched,
        margin,
        f"{case}: apogee change, one variable at a time (present {base:.0f} m; {MASS_NOTE})"
        + (f"\nalready above the {ceiling:.0f} m ceiling" if ceiling and base > ceiling else ""),
        conditions,
    )

    widened = {
        name: (min(low, present[name]), max(high, present[name]))
        for name, (low, high) in bounds.items()
    }
    searches = {"within_bounds": bounds}
    if set(outside) & set(searched):
        searches["as_built_limits"] = widened

    found = {}
    for label, limits in searches.items():
        start = {**present, **{n: best_value[n] for n in searched}}
        found[label] = design_search.search(
            height,
            present,
            {n: limits[n] for n in searched},
            margin=margin,
            other_starts=(start,),
        )

    rate = None
    if not arguments.no_mass_rate:
        rate = design_search.mass_exchange(build(present), arguments.mass_step, FINE_STEP)
        remarks.append(
            f"Exchange rate: +{arguments.mass_step:g} kg dry mass changes the apogee by "
            f"{rate:+.1f} m."
        )

    summary, table = [], []
    designs = {"present": present, **{SEARCHES[k]: v.values for k, v in found.items()}}
    for label, values in designs.items():
        flown = design_search.apogee(build(values), FINE_STEP)
        shape = design_search.with_design(geometry, values)
        gain = flown - base
        summary.append(
            {
                "design": label,
                "apogee_agl_m": flown,
                "gain_m": gain,
                "above_ceiling_m": "" if ceiling is None else max(flown - ceiling, 0.0),
                "mass_that_cancels_the_gain_kg": (
                    "" if rate is None else -arguments.mass_step * gain / rate
                ),
                "x_cp_m": design_search.centre_of_pressure(shape),
                "static_margin_cal": (
                    ""
                    if cg is None
                    else design_search.static_margin(shape, geometry, cg)
                ),
                "length_m": VehicleGeometry.model_validate(shape).total_length,
                "dry_mass_held_kg": mass,
            }
        )
    for name in bounds:
        row = {
            "variable": name,
            "present_m": present[name],
            "lower_m": bounds[name][0],
            "upper_m": bounds[name][1],
            "searched": name in searched,
            "best_single_gain_m": gains.get(name, ""),
        }
        for label, result in found.items():
            row[f"{label}_m"] = result.values[name]
        row["left_out_because"] = left_out.get(name, "")
        row["dry_mass_held_kg"] = mass
        table.append(row)
    given = {
        "cg_given_m": "" if cg is None else cg,
        "cfd_file": "" if arguments.cfd is None else arguments.cfd.name,
    }
    write_table(folder / "summary.csv", stated([{**row, **given} for row in summary]))
    write_table(folder / "best.csv", stated([{**row, **given} for row in table]))

    impulses = {
        label: design_search.part_impulses(scenario, values, correction, FINE_STEP)
        for label, values in designs.items()
    }
    components = [
        {
            "part": part,
            **{f"{label} (N s)": values[part] for label, values in impulses.items()},
            "dry_mass_held_kg": mass,
        }
        for part in impulses["present"]
    ]
    write_table(folder / "components.csv", stated(components))
    curves = {
        label: cfd_curves.curves(
            VehicleGeometry.model_validate(design_search.with_design(geometry, values)), correction
        )
        for label, values in designs.items()
    }
    columns = {"mach": curves["present"].mach}
    for label, curve in curves.items():
        columns[f"cx {label}"] = curve.cx
    columns["dry_mass_held_kg"] = np.full(columns["mach"].shape, mass)
    columns["conditions"] = [conditions] * len(columns["mach"])
    write_csv(folder / "cx.csv", columns)

    # The curves are shown as far as the present flight goes.
    short, result = monte_carlo.to_apogee(build(present))
    flown_mach = float(api.flight_history(short, result).mach.max())
    gains_text = ", ".join(f"{r['gain_m']:+.0f} m" for r in summary[1:])
    plot_components(
        folder / "components.png",
        impulses,
        curves,
        flown_mach,
        f"{case}: drag by part, present and best shape ({gains_text}; {MASS_NOTE})",
        conditions,
    )
    (folder / "remarks.txt").write_text("\n".join(remarks) + "\n")

    print(f"\n{case}")
    for remark in remarks:
        print(f"  {remark}")
    ordered = sorted(gains.items(), key=lambda item: -item[1])
    text = ", ".join(f"{name} {gain:+.1f}" for name, gain in ordered)
    print(f"  one at a time, best gain in bounds (m): {text}")
    for row in summary:
        print(
            f"  {row['design']:36s} {row['apogee_agl_m']:8.1f} m {row['gain_m']:+7.1f} m"
            f"  x_cp {row['x_cp_m']:.3f} m"
        )
    for name in searched:
        print(
            f"    {name:18s} {present[name]:.4f} -> "
            + ", ".join(f"{result.values[name]:.4f}" for result in found.values())
        )
    print(f"  evaluations {[r.evaluations for r in found.values()]}; wrote {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--cg", type=float, help="centre of mass at lift-off, m from the nose tip")
    parser.add_argument("--cfd", type=Path, help="CSV of CFD points (utils/post_processing/cfd_curves.py)")
    parser.add_argument("--bounds", type=Path, default=design_search.BOUNDS_FILE)
    parser.add_argument("--mass-step", type=float, default=0.1, help="kg, for the exchange rate")
    parser.add_argument("--no-mass-rate", action="store_true")
    arguments = parser.parse_args()
    if arguments.cg is not None and len(arguments.cases) > 1:
        parser.error("--cg belongs to one rocket: give one case")
    for case in arguments.cases:
        study(case, arguments)


if __name__ == "__main__":
    main()
