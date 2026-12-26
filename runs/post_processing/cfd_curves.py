"""c(M) from a few CFD points: which method, which Mach numbers, and the curves from a file.

Run from the project folder:
    python -m runs.post_processing.cfd_curves cs1 cs2a cs2b               methods and Mach numbers, synthetic
    python -m runs.post_processing.cfd_curves cs1 --points <file.csv>     also the curves of that CFD file
Writes output/<case>/<model>/cfd_curves/. A file's curve is also written as mach,cx, which a
rocket config can fly with aero = "cfd". Method and limits: utils/post_processing/cfd_curves.py.

The Mach numbers are chosen for all the cases given together (mach_choice.csv, the same in every
case folder; its column `cases` says which), so give all three. The truths they are tried on are
INVENTED curves: the ranking compares choices, it does not predict the error of real CFD.
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # a Figure object writes the file and opens no window
from rocket_physics import api
from rocket_physics.config.geometry import VehicleGeometry

from utils.flight import monte_carlo
from utils.post_processing import cfd_curves
from utils.case.aerodynamics import openrocket_cx
from utils.case.load_case import load_case, read_toml
from utils.output.results import run_folder, write_csv, write_table

USUAL = (0.3, 0.6, 0.9)
# Recommended before the truths with their own shapes were added; kept for comparison.
EARLIER = (0.3, 0.75, 0.85)
COUNTS = (3, 4, 5)
# Sets flown per count: the best by the first-order estimate, and by the estimate with no
# cancelling of errors along the flight. The final order is that of the flights.
FLOWN_BY_ESTIMATE, FLOWN_BY_BOUND = 20, 10
FLIGHT_STEP = 0.05  # s, of these flights; apogee within 0.6 m of the case's 0.01 s
# Below Mach 0.2 a compressible CFD solver converges badly (rule of thumb, not checked).
CANDIDATES = np.round(np.arange(0.2, 1.2001, 0.05), 3)
PLOT_MACH = np.linspace(0.05, 1.3, 251)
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


def stated_table(path: Path, rows: list[dict], conditions: str) -> None:
    write_table(path, [{**row, "conditions": conditions} for row in rows])


def stated_columns(path: Path, columns: dict, conditions: str) -> None:
    size = len(next(iter(columns.values())))
    write_csv(path, {**columns, "conditions": [conditions] * size})


def study_conditions(scenario: dict, ceiling: float | None) -> str:
    """What the study of the synthetic truths rests on."""
    base = monte_carlo.to_apogee(scenario)[1].metrics["apogee_agl"]
    return cfd_curves.conditions(
        ceiling=ceiling, base=base, extra=("the truths are invented (synthetic) not CFD",)
    )


def plot_methods(path, theory, points: np.ndarray, title: str, conditions: str) -> None:
    truths = cfd_curves.SYNTHETIC_TRUTHS
    figure = Figure(figsize=(20, 8.5))
    axes = figure.subplots(2, len(truths) // 2, sharex=True)
    for axis, (name, truth) in zip(axes.flat, truths.items(), strict=True):
        exact = truth(theory, PLOT_MACH)
        values = truth(theory, points)
        curves = {"truth": exact}
        for method in cfd_curves.METHODS:
            curves[method] = cfd_curves.reconstruct(method, points, values, theory, PLOT_MACH)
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
    foot = cfd_curves.stamp(figure, conditions)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, foot), ncols=7)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, foot + 0.04, 1, 1))
    figure.savefig(path, dpi=130)


def validate(scenario: dict, theory, points: np.ndarray, exact: dict) -> dict:
    """{truth: apogee error (m)} of the ratio method, by flying the truth and the curve.

    `exact` keeps the apogee of each truth, so that it is flown once per case.
    """
    short, _ = monte_carlo.to_apogee(scenario, FLIGHT_STEP)
    mach = np.array(short["rocket"]["aero"]["params"]["mach"])

    def apogee(cx):
        flown = cfd_curves.fly_with(short, cfd_curves.Curves(mach, {}, cx, mach < 0))
        return api.run_simulation("flight", flown).metrics["apogee_agl"]

    errors = {}
    for name, truth in cfd_curves.SYNTHETIC_TRUTHS.items():
        if name not in exact:
            exact[name] = apogee(truth(theory, mach))
        curve = cfd_curves.reconstruct("ratio", points, truth(theory, points), theory, mach)
        errors[name] = apogee(curve) - exact[name]
    return errors


def study(
    case: str, folder: Path, scenario: dict, theory, ceiling: float | None
) -> cfd_curves.Sensitivity:
    """The methods on one case. Returns its apogee sensitivity, for the choice of Mach numbers."""
    conditions = study_conditions(scenario, ceiling)
    points = np.array(USUAL)
    grid = PLOT_MACH[PLOT_MACH <= 1.2 + 1e-9]
    methods = cfd_curves.compare_methods(theory, points, grid)
    sensitivity = cfd_curves.apogee_sensitivity(scenario)
    for row in methods:
        truth, method = cfd_curves.SYNTHETIC_TRUTHS[row["truth"]], row["method"]
        values = truth(theory, points)

        def difference(mach, truth=truth, method=method, values=values):
            mach = np.maximum(mach, PLOT_MACH[0])
            curve = cfd_curves.reconstruct(method, points, values, theory, mach)
            return curve - truth(theory, mach)

        row["apogee_error_m"] = sensitivity.apogee_change(difference)
    stated_table(folder / "methods.csv", methods, conditions)
    stated_columns(
        folder / "apogee_sensitivity.csv",
        {"mach": sensitivity.nodes, "metres_per_unit_cx": sensitivity.metres_per_cx},
        conditions,
    )
    plot_methods(
        folder / "methods.png",
        theory,
        points,
        f"{case}: curves from synthetic points at Mach {USUAL}",
        conditions,
    )

    print(f"\n{case}: highest Mach node {sensitivity.nodes[-1]:.2f}")
    print(f"  {'method':10s} {'rms %':>7s} {'max % in':>9s} {'max % out':>10s} {'apogee m':>9s}")
    for method in cfd_curves.METHODS:
        rows = [row for row in methods if row["method"] == method]
        print(
            f"  {method:10s} {np.mean([r['rms_error_percent'] for r in rows]):7.2f}"
            f" {max(r['max_error_percent_inside'] for r in rows):9.2f}"
            f" {max(r['max_error_percent_outside'] for r in rows):10.2f}"
            f" {max(abs(r['apogee_error_m']) for r in rows):9.1f}"
        )
    return sensitivity


def choose(sensitivities: dict, studied: dict) -> None:
    """The same Mach numbers for all cases: shortlisted by the estimate, chosen by flying.

    `studied` is {case: (folder, scenario, theory, ceiling)}.
    """
    theories = {case: theory for case, (_, _, theory, _) in studied.items()}
    cases = "+".join(studied)
    ranked = {
        count: cfd_curves.rank_mach_sets(sensitivities, theories, CANDIDATES, count)
        for count in COUNTS
    }

    def row_of(count: int, choice: tuple) -> tuple[int, dict] | None:
        return next(((i, r) for i, r in enumerate(ranked[count]) if r["mach"] == choice), None)

    shortlist = {}
    for count, rows in ranked.items():
        by_bound = sorted(rows, key=lambda row: row["worst_bound_m"])
        sets = [row["mach"] for row in rows[:FLOWN_BY_ESTIMATE] + by_bound[:FLOWN_BY_BOUND]]
        sets += [c for c in (USUAL, EARLIER) if row_of(count, c)]
        shortlist[count] = list(dict.fromkeys(sets))

    # {choice: {case: {truth: flown apogee error}}}
    flown: dict = {}
    for case, (_, scenario, theory, _) in studied.items():
        exact: dict = {}
        for count, sets in shortlist.items():
            print(f"{case}: flying {len(sets)} sets of {count} Mach numbers", flush=True)
            for choice in sets:
                errors = validate(scenario, theory, np.array(choice), exact)
                flown.setdefault(choice, {})[case] = errors

    def worst_flown(choice: tuple, case: str | None = None) -> float:
        cases_of = [flown[choice][case]] if case else flown[choice].values()
        return max(abs(error) for errors in cases_of for error in errors.values())

    table, checks, best = [], [], {}
    for count, sets in shortlist.items():
        order = sorted(sets, key=worst_flown)
        best[count] = order[0]
        for rank, choice in enumerate(order, start=1):
            position, row = row_of(count, choice)
            table.append(
                {
                    "cases": cases,
                    "points": count,
                    "rank_flown": rank,
                    "flown_sets": len(order),
                    "mach": " ".join(map(str, choice)),
                    "flown_worst_error_m": worst_flown(choice),
                    **{f"flown_worst_{c}_m": worst_flown(choice, c) for c in studied},
                    "estimated_worst_error_m": row["worst_m"],
                    "estimated_without_cancelling_m": row["worst_bound_m"],
                    "rank_estimated": position + 1,
                    "of_all_sets": len(ranked[count]),
                }
            )
            checks += [
                {
                    "case": case,
                    "mach": " ".join(map(str, choice)),
                    "truth": truth,
                    "flown_apogee_error_m": error,
                }
                for case, errors in flown[choice].items()
                for truth, error in errors.items()
            ]

    for folder, scenario, _, ceiling in studied.values():
        conditions = study_conditions(scenario, ceiling)
        stated_table(folder / "mach_choice.csv", table, conditions)
        stated_table(folder / "mach_choice_flown.csv", checks, conditions)

    print(f"\nsame Mach numbers for {cases}; worst apogee error over invented truths, m:")
    for count in shortlist:
        print(f"  {count} points, best flown")
        for row in [r for r in table if r["points"] == count][:5]:
            each = ", ".join(f"{c} {row[f'flown_worst_{c}_m']:.1f}" for c in studied)
            print(
                f"    {row['mach']}: flown {row['flown_worst_error_m']:.1f} ({each}); "
                f"estimated {row['estimated_worst_error_m']:.1f}, no cancelling "
                f"{row['estimated_without_cancelling_m']:.1f}"
            )
    for reference in (USUAL, EARLIER):
        if reference in flown:
            print(f"  {reference}: flown {worst_flown(reference):.1f}")
    for count, choice in best.items():
        worst = max(
            ((case, truth, error) for case, errors in flown[choice].items()
             for truth, error in errors.items()),
            key=lambda item: abs(item[2]),
        )
        print(f"  best {count} {choice}: worst at {worst[0]} {worst[1]} {worst[2]:+.1f} m")


def from_file(
    path: Path, folder: Path, scenario: dict, ceiling: float | None, case: str = ""
) -> None:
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
    conditions = cfd_curves.conditions(
        source=path, synthetic=points.synthetic, ceiling=ceiling, base=apogee
    )

    stated_columns(
        folder / "curves.csv",
        {
            "mach": table.mach,
            "cx": table.cx,
            **{f"cx_{name}": curve for name, curve in table.parts.items()},
            "extrapolated": table.extrapolated.astype(int),
        },
        conditions,
    )
    cfd_curves.write_mach_cx(folder / "cfd_mach_cx.csv", table, conditions)
    stated_table(
        folder / "flight.csv",
        [
            {
                "cfd_file": path.name,
                "apogee_agl_m": apogee,
                "mach_max": report["mach_max"],
                "time_share_extrapolated": report["time_share"],
                "extrapolated_mach_ranges": "; ".join(f"{a}-{b}" for a, b in report["ranges"]),
            }
        ],
        conditions,
    )

    theory = cfd_curves.curves(geometry, None, table.mach)
    shown = table.mach <= 1.3
    figure = Figure(figsize=(9, 5.5))
    axis = figure.subplots()
    axis.plot(table.mach[shown], theory.cx[shown], color="#999999", label="theory (build-up)")
    axis.plot(table.mach[shown], table.cx[shown], color="#0072B2", label="corrected")
    kind = "synthetic" if points.synthetic else "CFD"
    for name, (mach, cx) in points.parts.items():
        if name == cfd_curves.TOTAL:
            scale = points.reference_area / geometry.reference_area
            axis.plot(mach, scale * cx, "o", color="black", label=f"{kind} points (total)")
    for low, high in correction.extrapolated_ranges(table.mach[0], 1.3):
        axis.axvspan(low, high, color="#E69F00", alpha=0.15)
    axis.axvline(report["mach_max"], color="black", linestyle=":", label="highest Mach flown")
    axis.set_title(f"{case}: c(M) from {path.name}\n(shaded: extrapolated, correction held)")
    axis.set_xlabel("Mach")
    axis.set_ylabel("drag coefficient")
    axis.set_xlim(table.mach[0], 1.3)
    axis.grid(True, alpha=0.3)
    axis.legend()
    foot = cfd_curves.stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 1, 1))
    figure.savefig(folder / "curves.png", dpi=130)

    print(
        f"  {path.name}: apogee {apogee:.0f} m, highest Mach {report['mach_max']:.2f}, "
        f"{report['time_share']:.0%} of the climb extrapolated, Mach ranges {report['ranges']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--points", type=Path, help="CSV of CFD points (utils/post_processing/cfd_curves.py)")
    arguments = parser.parse_args()

    sensitivities, studied = {}, {}
    for case in arguments.cases:
        scenario = load_case(case)
        ceiling = read_toml("cases", case).get("max_apogee")
        geometry = VehicleGeometry.model_validate(scenario["rocket"]["geometry"])
        folder = run_folder(case, scenario["dynamics"], "cfd_curves")

        def theory(mach, geometry=geometry):
            return openrocket_cx(geometry, np.asarray(mach, dtype=float))

        sensitivities[case] = study(case, folder, scenario, theory, ceiling)
        studied[case] = (folder, scenario, theory, ceiling)
        if arguments.points:
            from_file(arguments.points, folder, scenario, ceiling, case)
        print(f"wrote {folder}")
    choose(sensitivities, studied)


if __name__ == "__main__":
    main()
