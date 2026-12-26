"""The remarks of runs/post_processing/fin_sizing.py: what the results rest on and what to watch."""

import math

from utils.post_processing.fin_cfd import CfdFin
from utils.post_processing.fin_models import BODY_LIFT_K
from utils.post_processing.fin_search import Finalist, Problem, axis_values
from utils.post_processing.fin_settings import CHECKS

NEAR = 0.03  # a value this close to its limit (either side) is within model accuracy
FLUTTER_NOTE = (
    "Flutter: the aspect ratio used is that of ONE fin (semispan^2 / area). The definition of "
    "TN 4197 (single fin or mirrored pair) was not verified against the original; a mirrored "
    "pair would give about 0.4 of these flutter speeds."
)


def problem_conditions(problem: Problem) -> str:
    cg = problem.model.wet(problem.geometry).cg
    return conditions_line(
        problem.settings, problem.model, cg, problem.ceiling, problem.base.apogee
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
        f"lift (Galejs K = {BODY_LIFT_K:g}); pitch-moment damping ratio "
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


# -- notes on one design -------------------------------------------------------------------------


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
    for failure, key, limit, lower in CHECKS:
        if key not in line or not abs(line[key] - limits[limit]) <= NEAR * limits[limit]:
            continue
        passes = line[key] >= limits[limit] if lower else line[key] <= limits[limit]
        notes.append(
            f"{key} = {line[key]:.4g} {'passes' if passes else f'FAILS ({failure})'} {limit} = "
            f"{limits[limit]:g} by less than {NEAR:.0%}: within model accuracy"
        )
    return notes


# -- the search ----------------------------------------------------------------------------------


def remarks(
    problem: Problem,
    rows: list[dict],
    finalists: dict[str, Finalist],
    listed: dict[str, Finalist],
    conditions: str,
) -> list[str]:
    """remarks.txt: rows are those of grid.csv, listed the present fin and the short list."""
    lines = {name: finalist.line for name, finalist in listed.items()}
    result = [f"Conditions: {conditions}."]
    result += _present_and_limits(problem, lines)
    count = sum(not r["failed"] for r in rows)
    result.append(f"{len(rows)} designs evaluated, {count} pass the grid criteria.")
    if "best" in lines:
        result += _best(problem, lines)
    else:
        result.append("NO design passes every criterion: see grid.csv and map.png.")
    result += [describe(name, line) for name, line in lines.items()]
    error = max(line["planar_margin_error_cal"] for line in lines.values())
    result.append(f"Planar static margin differs from the linear analysis by <= {error:.4f} cal.")
    mach = max(float(f.analysis.series["mach"].max()) for f in finalists.values())
    if mach > 1.0:
        result.append(
            f"Finalists reach Mach {mach:.2f}: above Mach 1 the library's fin slope is half of "
            "linear theory's (margin on the low side) and the flutter formula is subsonic."
        )
    scale = problem.model.scale
    result.append(f"Masses: the parts of config/mass/{problem.case}.toml scaled by {scale:.4f}.")
    return result


def _present_and_limits(problem: Problem, lines: dict[str, dict]) -> list[str]:
    """The present fin, and what is weak about the criteria."""
    settings, now = problem.settings, lines["present"]
    result = []
    if now["failed"]:
        result.append(f"WARNING: THE PRESENT FIN FAILS: {now['failed']}. Limits not tuned.")
    if min(lines[name]["flutter_margin"] for name in ["present", "best"] if name in lines) < 2.0:
        result.append(
            "Flutter depends directly on the PLACEHOLDER shear modulus (margin ~ sqrt(G)): get "
            "the real plate data before trusting or rejecting a fin."
        )
    result.append(FLUTTER_NOTE)
    result.append(
        f"The margin at {settings['criterion']['incidence_deg']:g} deg includes body lift; the "
        "planar flights (alpha, settle time, apogee in wind) use the library WITHOUT body lift, "
        "so they are optimistic on stability at incidence."
    )
    margins = "; ".join(f"{k} {v['margin_liftoff_cal']:.2f} cal" for k, v in lines.items())
    result.append(
        f"Margin on the rail at lift-off (information, not a criterion): {margins}."
    )
    cutoff = settings["window"]["speed_cutoff"]
    for label, line in lines.items():
        if line["rail_exit_speed_m_s"] < cutoff:
            result.append(
                f"{label.capitalize()}: leaves the rail at {line['rail_exit_speed_m_s']:.1f} m/s, "
                f"below the {cutoff:g} m/s cut-off; rail exit is judged all the same."
            )
        notes = near_limits(line, settings["criterion"])
        result += [f"{label.capitalize()}: {note}." for note in notes]
    ceiling, apogee = problem.ceiling, problem.base.apogee
    if ceiling is not None and apogee > ceiling:
        result.append(
            f"The present rocket already flies {apogee:.0f} m, above the {ceiling:.0f} m "
            "ceiling: reported, not penalised."
        )
    return result


def _best(problem: Problem, lines: dict[str, dict]) -> list[str]:
    """What the best fin gains, and whether the search was wide enough to trust it."""
    now, best = lines["present"], lines["best"]
    result = [
        f"Best: {best['apogee_agl_m'] - now['apogee_agl_m']:+.0f} m against the present fin, "
        f"airframe {best['airframe_mass_kg'] - now['airframe_mass_kg']:+.3f} kg."
    ]
    for label, line in lines.items():
        if label != "present":
            notes = grid_edges(line, problem.settings)
            result += [f"{label.capitalize()}: {note}." for note in notes]
    second = lines["alt1"]["planar_apogee_wind_m"] if "alt1" in lines else -math.inf
    ahead = best["planar_apogee_wind_m"] - second
    if ahead < 5:
        result.append(
            f"best and alt1 are within {ahead:.1f} m: a tie at the accuracy of the models."
        )
    tail = problem.geometry["tail_transition"]["length"]
    if best["tip_overhang_m"] > tail:
        result.append(
            f"Best: the fin tip reaches {1000 * (best['tip_overhang_m'] - tail):.0f} mm "
            f"behind the rocket's aft end (present fin: "
            f"{1000 * (now['tip_overhang_m'] - tail):.0f} mm): check the landing."
        )
    return result


# -- the fin of a CFD file -----------------------------------------------------------------------


def cfd_conditions(problem: Problem, cfd: CfdFin) -> str:
    kind = "SYNTHETIC, NOT CFD" if cfd.synthetic else "CFD, not verified here"
    row = f"CFD row: {cfd.path.name} ({kind})"
    return problem_conditions(problem).replace("no CFD", row)


def cfd_remarks(problem: Problem, rows: list[dict], conditions: str) -> list[str]:
    old, new = rows
    result = [f"Conditions: {conditions}."]
    result += [describe(r["values_from"], r) for r in rows]
    result.append(
        f"CFD minus build-up: smallest margin {new['margin_min_cal'] - old['margin_min_cal']:+.2f} "
        f"cal; at incidence "
        f"{new['margin_incidence_min_cal'] - old['margin_incidence_min_cal']:+.2f} cal; apogee "
        f"{new['apogee_agl_m'] - old['apogee_agl_m']:+.0f} m; verdict "
        f"'{old['failed'] or 'passes'}' -> '{new['failed'] or 'passes'}'."
    )
    result.append("Damping: build-up distribution scaled by the CFD/build-up slope ratio.")
    result.append("Body lift is added on top of the zero-incidence CFD values.")
    result.append(FLUTTER_NOTE)
    for row in rows:
        notes = near_limits(row, problem.settings["criterion"])
        result += [f"{row['values_from']}: {note}." for note in notes]
    return result
