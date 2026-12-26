"""Fin sizing: which span and chord are stable, how high each flies, a short list for CFD.

Run from the project folder:
    python -m runs.post_processing.fin_sizing cs1                  # the search (some minutes)
    python -m runs.post_processing.fin_sizing cs1 --cfd file.csv   # only the fin of a CFD file, CFD vs build-up
Settings and limits: config/design/fins.toml. Masses: config/mass/<case>.toml (EXAMPLES).
Writes output/<case>/point/fin_sizing/. Models and formulas: utils/post_processing/fin_sizing.py.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # a Figure object writes the file and opens no window
from matplotlib.lines import Line2D

from utils.flight import monte_carlo
from utils.post_processing import design_search, fin_mass, fin_sizing
from utils.post_processing.cfd_curves import stamp
from utils.case.load_case import load_case, read_toml
from utils.output.results import run_folder, write_table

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
NEAR = 0.03  # a value this close to its limit (either side) is within model accuracy
FLUTTER_NOTE = (
    "Flutter: the aspect ratio used is that of ONE fin (semispan^2 / area). The definition of "
    "TN 4197 (single fin or mirrored pair) was not verified against the original; a mirrored "
    "pair would give about 0.4 of these flutter speeds."
)


def conditions_line(settings: dict, model, cg: float, ceiling, base: float) -> str:
    """One line without commas, for every CSV row and figure."""
    limits, material = settings["criterion"], settings["material"]
    mass = "EXAMPLE mass list (not weighed)" if model.example else "mass file of the user"
    text = [
        f"{mass}: present CG at lift-off {cg:.3f} m from the nose tip",
        f"limits (our choice; no competition rule): margin {limits['min_static_margin_cal']:g}-"
        f"{limits['max_static_margin_cal']:g} cal at zero incidence and >= "
        f"{limits['min_incidence_margin_cal']:g} cal at {limits['incidence_deg']:g} deg with body "
        f"lift (Galejs K = {fin_sizing.BODY_LIFT_K:g}); pitch-moment damping ratio "
        f"{limits['min_damping_ratio']:g}-{limits['max_damping_ratio']:g}; alpha <= "
        f"{limits['max_angle_of_attack_deg']:g} deg (finalists only); flutter margin >= "
        f"{limits['min_flutter_margin']:g}",
        "planar flights use the library WITHOUT body lift",
        f"flutter with G = {material['shear_modulus'] / 1e9:g} GPa (PLACEHOLDER)",
        "drag and lift: build-up theory (no CFD)",
        "NOT checked: 6DOF and roll; fin root strength; ground impact of the fins",
    ]
    if ceiling is not None and base > ceiling:
        text.append(f"present rocket already above the {ceiling:.0f} m ceiling (not penalised)")
    return "; ".join(text)


def run_planar(job):
    design, settings, c_mq, cfd, calm, duration = job
    return fin_sizing.planar(design, settings, c_mq, cfd=cfd, calm=calm, duration=duration)


def axis_values(axis: dict, divide: int = 1) -> np.ndarray:
    step = axis["step"] / divide
    count = math.floor((axis["upper"] - axis["lower"]) / step + 1e-9)  # never past upper
    return np.round(axis["lower"] + step * np.arange(count + 1), 6)


def around(value: float, axis: dict, divide: int) -> list[float]:
    """Finer values within one grid step of `value`, inside the bounds."""
    fine = axis_values(axis, divide)
    return [float(v) for v in fine if abs(v - value) <= axis["step"] + 1e-9]


def passing(rows: list[dict]) -> list[dict]:
    return sorted((r for r in rows if not r["failed"]), key=lambda r: -r["apogee_agl_m"])


def search(pool, scenario, model, settings, duration) -> list[dict]:
    """The grid of every variant, then finer around the best of the two best variants."""
    grid = settings["grid"]

    def task(variant, span, chord):
        return fin_sizing.Task(scenario, model, settings, variant, span, chord, duration)

    tasks = [
        task(variant, float(span), float(chord))
        for variant in settings["variant"]
        for span in axis_values(grid["semispan"])
        for chord in axis_values(grid["root_chord"])
    ]
    rows = [{**r, "stage": "grid"} for r in pool.map(fin_sizing.evaluate, tasks, chunksize=4)]

    variants = {v["name"]: v for v in settings["variant"]}
    tops = {}
    for r in passing(rows):
        tops.setdefault(r["variant"], r)
    done = {(r["variant"], r["semispan_m"], r["root_chord_m"]) for r in rows}
    finer = [
        task(variants[name], span, chord)
        for name, top in list(tops.items())[:2]
        for span in around(top["semispan_m"], grid["semispan"], grid["refine"])
        for chord in around(top["root_chord_m"], grid["root_chord"], grid["refine"])
        if (name, span, chord) not in done
    ]
    rows += [{**r, "stage": "refine"} for r in pool.map(fin_sizing.evaluate, finer, chunksize=4)]
    return rows


def fly_finalists(pool, scenario, model, settings, designs: dict) -> dict:
    """{name: (design scenario, fine analysis, planar in wind, planar calm, row)}."""
    built, analyses, jobs = {}, {}, []
    for name, (variant, values) in designs.items():
        built[name] = fin_sizing.design_scenario(scenario, model, values)
        analyses[name] = fin_sizing.analyse(built[name], settings, max_step=fin_sizing.FINE_STEP)
        c_mq = analyses[name].values["c_mq_rail"]
        duration = analyses[name].apogee_time + 2.0
        for calm in (False, True):
            jobs.append((built[name], settings, c_mq, None, calm, duration))
    flights = list(pool.map(run_planar, jobs))

    result = {}
    for index, name in enumerate(designs):
        windy, calm = flights[2 * index], flights[2 * index + 1]
        found = analyses[name]
        line = fin_sizing.row(designs[name][0], built[name], model, found, settings)
        line["alpha_max_deg"] = windy["alpha_max_deg"]
        line["failed"] = " ".join(fin_sizing.acceptance(line, settings["criterion"]))
        same = fin_sizing.static_margin_of(built[name], windy["mach"], windy["mass_kg"])
        line.update(
            settle_time_s=windy["settle_time_s"],
            planar_rail_exit_speed_m_s=windy["rail_exit_speed_m_s"],
            planar_margin_rail_cal=windy["margin_rail_cal"],
            planar_margin_error_cal=float(np.max(np.abs(windy["static_margin_cal"] - same))),
            planar_apogee_calm_m=calm["apogee"],
            planar_apogee_wind_m=windy["apogee"],
            weathercock_loss_m=calm["apogee"] - windy["apogee"],
        )
        result[name] = (built[name], found, windy, calm, line)
    return result


def shortlist(finalists: dict) -> list[str]:
    """Names of the finalists that pass everything, highest planar apogee in wind first."""
    good = [n for n, f in finalists.items() if n != "present" and not f[4]["failed"]]
    return sorted(good, key=lambda n: -finalists[n][4]["planar_apogee_wind_m"])[:3]


def grid_edges(line: dict, settings: dict) -> list[str]:
    """Where a design sits on the grid: the first or last value tried, the extreme thickness."""
    notes = []
    for key, axis in [("semispan_m", "semispan"), ("root_chord_m", "root_chord")]:
        values = axis_values(settings["grid"][axis])
        if line[key] <= values[0] + 1e-9:
            notes.append(f"{axis} is at the lower GRID BOUND ({line[key]:g} m)")
        if line[key] >= values[-1] - 1e-9:
            notes.append(f"{axis} is at the upper GRID BOUND ({line[key]:g} m)")
    thicknesses = sorted({v["thickness"] for v in settings["variant"]})
    if line["thickness_m"] in (thicknesses[0], thicknesses[-1]):
        which = "thinnest" if line["thickness_m"] == thicknesses[0] else "thickest"
        notes.append(f"its thickness is the {which} tried")
    return notes


def near_limits(line: dict, limits: dict) -> list[str]:
    """Criteria within NEAR of their limit, on the passing or the failing side."""
    notes = []
    for failure, key, limit, lower in fin_sizing.CHECKS:
        if key not in line or not abs(line[key] - limits[limit]) <= NEAR * limits[limit]:
            continue
        passes = line[key] >= limits[limit] if lower else line[key] <= limits[limit]
        notes.append(
            f"{key} = {line[key]:.4g} {'passes' if passes else f'FAILS ({failure})'} {limit} = "
            f"{limits[limit]:g} by less than {NEAR:.0%}: within model accuracy"
        )
    return notes


# -- figures -------------------------------------------------------------------------------------


def edges(values: np.ndarray) -> np.ndarray:
    step = values[1] - values[0]
    return np.concatenate([values - step / 2, [values[-1] + step / 2]])


def plot_map(path, rows, settings, present, best, title, conditions) -> None:
    grid = settings["grid"]
    spans = axis_values(grid["semispan"])
    chords = axis_values(grid["root_chord"])
    on_grid = [r for r in rows if r["stage"] == "grid"]
    limits = settings["criterion"]
    colour_range = [min(r["apogee_agl_m"] for r in on_grid), max(r["apogee_agl_m"] for r in on_grid)]

    figure = Figure(figsize=(15, 10))
    columns = 3
    count = len(settings["variant"]) // columns + 1  # one more panel for the legend
    axes = list(figure.subplots(count, columns).flat)
    mesh = None
    for axis, variant in zip(axes, settings["variant"], strict=False):
        own = {(r["semispan_m"], r["root_chord_m"]): r for r in on_grid
               if r["variant"] == variant["name"]}  # fmt: skip

        def table(key, own=own):
            return np.array([[own[float(s), float(c)][key] for c in chords] for s in spans])

        mesh = axis.pcolormesh(
            1000 * edges(chords),
            1000 * edges(spans),
            table("apogee_agl_m"),
            vmin=colour_range[0],
            vmax=colour_range[1],
            cmap="viridis",
        )
        for key, level, style, colour in [
            ("margin_min_cal", limits["min_static_margin_cal"], "-", "red"),
            ("margin_max_cal", limits["max_static_margin_cal"], "--", "red"),
            ("margin_incidence_min_cal", limits["min_incidence_margin_cal"], "-", "magenta"),
        ]:
            values = table(key)
            if values.min() < level < values.max():
                lines = axis.contour(
                    1000 * chords, 1000 * spans, values, [level], colors=colour, linestyles=style
                )
                axis.clabel(lines, fmt=f"{level:g} cal", fontsize=8)
        for failure, (marker, _) in MARKS.items():
            points = [(c, s) for (s, c), r in own.items() if failure in r["failed"].split()]
            if points:
                x, y = 1000 * np.array(points).T
                if marker in HOLLOW:
                    size = 70 if marker == "o" else 45
                    axis.scatter(x, y, s=size, marker=marker, facecolors="none",
                                 edgecolors="white", linewidths=1.0)  # fmt: skip
                else:
                    axis.scatter(x, y, s=18, marker=marker, color="white", linewidths=1.0)
        for line, colour, marker, size in [(present, PRESENT, "*", 18), (best, "red", "D", 9)]:
            if line is not None and line["variant"] == variant["name"]:
                axis.plot(
                    1000 * line["root_chord_m"],
                    1000 * line["semispan_m"],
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
    handles = [
        Line2D([], [], color="red", label=f"margin {limits['min_static_margin_cal']:g} cal (min)"),
        Line2D([], [], color="red", ls="--",
               label=f"margin {limits['max_static_margin_cal']:g} cal (max)"),  # fmt: skip
        Line2D([], [], color="magenta",
               label=f"margin {limits['min_incidence_margin_cal']:g} cal at "
               f"{limits['incidence_deg']:g} deg with body lift (min)"),  # fmt: skip
        *(
            Line2D([], [], color="black", ls="", marker=marker, label=label,
                   markerfacecolor="none")  # fmt: skip
            for marker, label in MARKS.values()
        ),
        Line2D([], [], color=PRESENT, ls="", marker="*", markersize=14, label="present fin"),
        Line2D([], [], color="red", ls="", marker="D", label="best fin"),
        Line2D([], [], ls="", label="no mark = passes the grid criteria"),
    ]
    axes[-1].legend(handles=handles, loc="center", fontsize=11)
    figure.suptitle(title)
    foot = stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 0.93, 0.97))
    bar = figure.add_axes((0.945, 0.1, 0.012, 0.8))
    figure.colorbar(mesh, cax=bar, label="apogee above ground (m), point mass, no wind")
    figure.savefig(path, dpi=110)


def plot_stability(path, finalists, names, settings, title, conditions) -> None:
    limits = settings["criterion"]
    figure = Figure(figsize=(14, 6))
    margin, damping = figure.subplots(1, 2)
    for name, colour in zip(names, [PRESENT, BEST], strict=False):
        found = finalists[name][1]
        t = found.series["t_s"]
        margin.plot(t, found.series["margin_cal"], color=colour, label=f"{name}: zero incidence")
        margin.plot(t, found.series["margin_incidence_cal"], color=colour, ls="-.",
                    label=f"{name}: at {limits['incidence_deg']:g} deg with body lift")  # fmt: skip
        damping.plot(t, found.series["damping_ratio"], color=colour, label=name)
    margin.axhline(limits["min_incidence_margin_cal"], color="magenta", ls=":", lw=1.5,
                   label=f"limit at {limits['incidence_deg']:g} deg")  # fmt: skip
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
    figure.suptitle(title)
    foot = stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 1, 0.96))
    figure.savefig(path, dpi=110)


def plot_planar(path, finalists, names, settings, title, conditions) -> None:
    wind = settings["wind"]
    figure = Figure(figsize=(14, 6))
    zoom, whole = figure.subplots(1, 2)
    for name, colour in zip(names, [PRESENT, BEST], strict=False):
        flight = finalists[name][2]
        t = flight["t_s"] - flight["gust_time"]
        for axis in [zoom, whole]:
            axis.plot(t, flight["alpha_deg"], color=colour, label=name, lw=1.4)
    for axis in [zoom, whole]:
        for level, style in [(wind["settle_angle_deg"], ":"),
                             (settings["criterion"]["max_angle_of_attack_deg"], "--")]:  # fmt: skip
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
    figure.suptitle(title)
    foot = stamp(figure, conditions)
    figure.tight_layout(rect=(0, foot, 1, 0.96))
    figure.savefig(path, dpi=110)


# -- the two studies -----------------------------------------------------------------------------


def describe(name: str, line: dict) -> str:
    return (
        f"{name:8s} {line['variant']:12s} span {1000 * line['semispan_m']:.1f}  chord "
        f"{1000 * line['root_chord_m']:.1f}/{1000 * line['tip_chord_m']:.1f}  t "
        f"{1000 * line['thickness_m']:.1f} mm | margin {line['margin_min_cal']:.2f}-"
        f"{line['margin_max_cal']:.2f} cal (rail exit {line['margin_rail_cal']:.2f}; on the rail "
        f"at lift-off {line['margin_liftoff_cal']:.2f}, information) | at incidence "
        f"{line['margin_incidence_min_cal']:.2f} cal | zeta "
        f"{line['damping_min']:.3f}-{line['damping_max']:.3f} | flutter "
        f"{line['flutter_margin']:.2f} | alpha {line['alpha_max_deg']:.1f} deg | apogee "
        f"{line['apogee_agl_m']:.0f} m (planar wind {line['planar_apogee_wind_m']:.0f} m) | "
        f"{'FAILS ' + line['failed'] if line['failed'] else 'passes'}"
    )


def setup(case: str):
    settings = fin_sizing.load_settings()
    model = fin_mass.load_mass_model(case, settings["material"]["density"])
    scenario = load_case(case, model="point")
    geometry = scenario["rocket"]["geometry"]
    present = design_search.design_values(geometry)
    design = fin_sizing.design_scenario(scenario, model, present)
    found = fin_sizing.analyse(design, settings, max_step=fin_sizing.FINE_STEP)
    ceiling = read_toml("cases", case).get("max_apogee")
    conditions = conditions_line(
        settings, model, model.wet(geometry).cg, ceiling, found.apogee
    )
    return settings, model, scenario, present, found, conditions


def study(case: str) -> None:
    settings, model, scenario, present, base, conditions = setup(case)
    folder = run_folder(case, "point", "fin_sizing")
    geometry = scenario["rocket"]["geometry"]
    fins = geometry["fins"]
    with ProcessPoolExecutor(monte_carlo.WORKERS) as pool:
        rows = search(pool, scenario, model, settings, base.apogee_time + 2.5)

        # Finalists: the present fin and the best passing design of each variant.
        designs = {"present": ("present", present)}
        variants = {v["name"]: v for v in settings["variant"]}
        for line in passing(rows):
            name = line["variant"]
            if name not in designs:
                designs[name] = (
                    name,
                    fin_sizing.fin_values(
                        geometry, variants[name], line["semispan_m"], line["root_chord_m"]
                    ),
                )
        finalists = fly_finalists(pool, scenario, model, settings, designs)

    listed = shortlist(finalists)
    labels = ["best", "alt1", "alt2"]
    lines = {"present": finalists["present"][4]}
    lines |= {label: finalists[name][4] for label, name in zip(labels, listed, strict=False)}
    finalists |= {label: finalists[name] for label, name in zip(labels, listed, strict=False)}
    # the present fin keeps its own variant name in the table
    matching = [
        v["name"]
        for v in settings["variant"]
        if math.isclose(v["thickness"], fins["thickness"])
        and math.isclose(v["taper"], fins["tip_chord"] / fins["root_chord"])
        and "sweep_deg" not in v
    ]
    lines["present"]["variant"] = matching[0] if matching else "present"

    write_table(folder / "grid.csv", [{**r, "conditions": conditions} for r in rows])
    write_table(
        folder / "candidates.csv",
        [{"candidate": k, **v, "conditions": conditions} for k, v in lines.items()],
    )

    now, best = lines["present"], lines.get("best")
    remarks = [f"Conditions: {conditions}."]
    if now["failed"]:
        remarks.append(f"WARNING: THE PRESENT FIN FAILS: {now['failed']}. Limits not tuned.")
    if min(now["flutter_margin"], best["flutter_margin"] if best else math.inf) < 2.0:
        remarks.append(
            "Flutter depends directly on the PLACEHOLDER shear modulus (margin ~ sqrt(G)): get "
            "the real plate data before trusting or rejecting a fin."
        )
    remarks.append(FLUTTER_NOTE)
    remarks.append(
        f"The margin at {settings['criterion']['incidence_deg']:g} deg includes body lift; the "
        "planar flights (alpha, settle time, apogee in wind) use the library WITHOUT body lift, "
        "so they are optimistic on stability at incidence."
    )
    remarks.append(
        "Margin on the rail at lift-off (information, not a criterion): "
        + "; ".join(f"{k} {v['margin_liftoff_cal']:.2f} cal" for k, v in lines.items())
        + "."
    )
    cutoff = settings["window"]["speed_cutoff"]
    for label, line in lines.items():
        if line["rail_exit_speed_m_s"] < cutoff:
            remarks.append(
                f"{label.capitalize()}: leaves the rail at {line['rail_exit_speed_m_s']:.1f} m/s, "
                f"below the {cutoff:g} m/s cut-off; rail exit is judged all the same."
            )
        notes = near_limits(line, settings["criterion"])
        remarks += [f"{label.capitalize()}: {note}." for note in notes]
    ceiling = read_toml("cases", case).get("max_apogee")
    if ceiling is not None and base.apogee > ceiling:
        remarks.append(
            f"The present rocket already flies {base.apogee:.0f} m, above the {ceiling:.0f} m "
            "ceiling: reported, not penalised."
        )
    count = sum(not r["failed"] for r in rows)
    remarks.append(f"{len(rows)} designs evaluated, {count} pass the grid criteria.")
    if best is None:
        remarks.append("NO design passes every criterion: see grid.csv and map.png.")
    else:
        remarks.append(
            f"Best: {best['apogee_agl_m'] - now['apogee_agl_m']:+.0f} m against the present fin, "
            f"airframe {best['airframe_mass_kg'] - now['airframe_mass_kg']:+.3f} kg."
        )
        for label, line in lines.items():
            if label != "present":
                notes = grid_edges(line, settings)
                remarks += [f"{label.capitalize()}: {note}." for note in notes]
        apogees = [lines[n]["planar_apogee_wind_m"] for n in lines if n != "present"]
        if len(apogees) > 1 and apogees[0] - apogees[1] < 5:
            remarks.append(
                f"best and alt1 are within {apogees[0] - apogees[1]:.1f} m: a tie at the accuracy "
                "of the models."
            )
        tail = geometry["tail_transition"]["length"]
        if best["tip_overhang_m"] > tail:
            remarks.append(
                f"Best: the fin tip reaches {1000 * (best['tip_overhang_m'] - tail):.0f} mm "
                f"behind the rocket's aft end (present fin: "
                f"{1000 * (now['tip_overhang_m'] - tail):.0f} mm): check the landing."
            )
    remarks += [describe(name, line) for name, line in lines.items()]
    error = max(line["planar_margin_error_cal"] for line in lines.values())
    remarks.append(f"Planar static margin differs from the linear analysis by <= {error:.4f} cal.")
    mach = max(float(f[1].series["mach"].max()) for f in finalists.values())
    if mach > 1.0:
        remarks.append(
            f"Finalists reach Mach {mach:.2f}: above Mach 1 the library's fin slope is half of "
            "linear theory's (margin on the low side) and the flutter formula is subsonic."
        )
    remarks.append(f"Masses: the parts of config/mass/{case}.toml scaled by {model.scale:.4f}.")

    shown = ["present", "best"] if best else ["present"]
    plot_map(
        folder / "map.png",
        rows,
        settings,
        now,
        best,
        f"{case}: apogee and acceptance over fin span and chord (root trailing edge fixed)",
        conditions,
    )
    plot_stability(folder / "stability.png", finalists, shown, settings,
                   f"{case}: static margin and damping, rail exit to apogee", conditions)  # fmt: skip
    wind = settings["wind"]
    plot_planar(
        folder / "planar.png",
        finalists,
        shown,
        settings,
        f"{case}: planar 3DOF; headwind {wind['speed']:g} m/s and a {wind['gust']:g} m/s gust at "
        f"{wind['gust_height']:g} m",
        conditions,
    )
    (folder / "remarks.txt").write_text("\n".join(remarks) + "\n")
    print(f"\n{case}")
    print("\n".join(f"  {r}" for r in remarks[1:]))
    print(f"  wrote {folder}")


def study_cfd(case: str, path: Path) -> None:
    """The fin named in a CFD file: build-up values against CFD values."""
    settings, model, scenario, present, _, conditions = setup(case)
    cfd = fin_sizing.read_cfd_fin(path, model.rocket)
    values = {**present}
    for key, value in cfd.dimensions.items():
        values[f"fin_{key}"] = value
    design = fin_sizing.design_scenario(scenario, model, values)
    kind = "SYNTHETIC, NOT CFD" if cfd.synthetic else "CFD, not verified here"
    conditions = conditions.replace("no CFD", f"CFD row: {path.name} ({kind})")

    rows = []
    for label, data in [("build-up", None), ("cfd", cfd)]:
        found = fin_sizing.analyse(design, settings, cfd=data, max_step=fin_sizing.FINE_STEP)
        flight = fin_sizing.planar(
            design,
            settings,
            found.values["c_mq_rail"],
            cfd=data,
            duration=found.apogee_time + 2.0,
        )
        line = fin_sizing.row(cfd.name, design, model, found, settings)
        line["alpha_max_deg"] = flight["alpha_max_deg"]
        line["planar_apogee_wind_m"] = flight["apogee"]
        line["failed"] = " ".join(fin_sizing.acceptance(line, settings["criterion"]))
        rows.append({"values_from": label, **line, "conditions": conditions})

    folder = run_folder(case, "point", "fin_sizing")
    write_table(folder / f"cfd_{path.stem}.csv", rows)
    old, new = rows
    remarks = [f"Conditions: {conditions}."]
    remarks += [describe(r["values_from"], r) for r in rows]
    remarks.append(
        f"CFD minus build-up: smallest margin {new['margin_min_cal'] - old['margin_min_cal']:+.2f} "
        f"cal; at incidence "
        f"{new['margin_incidence_min_cal'] - old['margin_incidence_min_cal']:+.2f} cal; apogee "
        f"{new['apogee_agl_m'] - old['apogee_agl_m']:+.0f} m; verdict "
        f"'{old['failed'] or 'passes'}' -> '{new['failed'] or 'passes'}'."
    )
    remarks.append("Damping: build-up distribution scaled by the CFD/build-up slope ratio.")
    remarks.append("Body lift is added on top of the zero-incidence CFD values.")
    remarks.append(FLUTTER_NOTE)
    for row in rows:
        notes = near_limits(row, settings["criterion"])
        remarks += [f"{row['values_from']}: {note}." for note in notes]
    (folder / f"cfd_{path.stem}.txt").write_text("\n".join(remarks) + "\n")
    print("\n".join(remarks))
    print(f"wrote {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--cfd", type=Path, help="CFD data of one fin (utils/post_processing/fin_sizing.py)")
    arguments = parser.parse_args()
    if arguments.cfd:
        study_cfd(arguments.case, arguments.cfd)
    else:
        study(arguments.case)


if __name__ == "__main__":
    main()
