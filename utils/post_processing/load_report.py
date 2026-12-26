"""Tables, figures and printout of runs/post_processing/loads.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from utils.output.results import write_csv, write_table
from utils.post_processing import load_sweep
from utils.post_processing.load_forces import normal_slopes, script_state, weights
from utils.post_processing.load_structure import unchecked_joints
from utils.post_processing.load_study import COMPARISON, LoadStudy

MACH_LIMIT = 0.8  # above it the subsonic aerodynamic model is not reliable
LABELS = ["axial force N (N), + tension", "shear force V (N)", "bending moment M (N m)"]


# -- tables --------------------------------------------------------------------------------------


def write_tables(folder: Path, structure, flight, study: LoadStudy, gust: float, motor) -> None:
    stresses = section_stress_rows(structure, flight, study.in_flight, study.parachute)
    write_table(folder / "worst_case.csv", study.worst)
    write_csv(folder / "loads_over_time.csv", time_columns(structure, flight, study.flight, gust))
    write_table(folder / "screw_study.csv", load_sweep.screw_study(structure, [study.design]))
    write_table(folder / "section_stress.csv", stresses)
    write_table(folder / "mismatch.csv", load_sweep.mismatches(structure, flight, motor))
    write_table(folder / "parachute.csv", opening_rows(structure, study))


def opening_rows(structure, study: LoadStudy) -> list[dict]:
    return load_sweep.parachute_table(structure, study.parachute, study.openings)


def time_columns(structure, flight, swept, gust: float) -> dict:
    states = flight.states
    columns = {
        "t_s": flight.t,
        "height_m": flight.height,
        "air_speed_m_s": [s.air_speed for s in states],
        "mach": [s.mach for s in states],
        "q_pa": [s.q for s in states],
        "alpha_deg": [s.alpha_deg for s in states],
        "alpha_uncapped_deg": flight.alpha_uncapped_deg,
        "alpha_capped": flight.capped.astype(int),
        "on_rail": flight.on_rail.astype(int),
        "gust_m_s": np.full(flight.t.size, gust),
        "thrust_n": [s.thrust for s in states],
        "propellant_fraction": [s.propellant for s in states],
        "structure_mass_kg": [load_sweep.structure_mass(structure, s.propellant) for s in states],
        "flown_mass_kg": flight.flown_mass,
        "flown_drag_n": flight.flown_drag,
    }
    for j, joint in enumerate(structure.joints):
        columns[f"{joint.tag}_N_n"] = swept.n[:, j]
        columns[f"{joint.tag}_V_n"] = swept.v[:, j]
        columns[f"{joint.tag}_M_nm"] = swept.m[:, j]
        columns[f"{joint.tag}_screw_n"] = swept.screw[:, j]
    return columns


def section_stress_rows(structure, flight, in_flight: list, parachute: list) -> list[dict]:
    """The highest stress in every section, and whether it comes from the rail."""

    def peak(cases):
        return load_sweep.peak_stress(structure, [case.solve(structure) for case in cases])

    pairs = list(zip(in_flight, flight.on_rail, strict=True))
    on_rail = peak([case for case, rail in pairs if rail])
    elsewhere = peak([case for case, rail in pairs if not rail] + parachute)
    return [
        {
            "section": name,
            "max_screening_stress_mpa": max(on, off) / 1e6,
            "on_the_rail": int(on > off),
        }
        for name, on, off in zip(structure.names, on_rail, elsewhere, strict=True)
    ]


# -- figures -------------------------------------------------------------------------------------


def figure_title(case: str, structure_name: str, flight) -> str:
    title = f"{case}, structure '{structure_name}': largest and smallest loads"
    if structure_name == "example":
        title += "\nEXAMPLE STRUCTURE (placeholder values, not FX27)"
    if mach_warning(flight):
        title += f"\nMach above {MACH_LIMIT:g} in this flight: subsonic model not reliable"
    return title


def plot_envelope(path: Path, structure, swept: dict, title: str) -> None:
    """Largest and smallest N, V, M at every position, for each set of cases."""
    figure = Figure(figsize=(10, 10), layout="constrained")
    axes = figure.subplots(3, 1, sharex=True)
    styles = [("C0", "-"), ("C3", "--"), ("C2", ":")]
    for axis, name, label in zip(axes, ("grid_n", "grid_v", "grid_m"), LABELS, strict=True):
        for (source, data), (colour, style) in zip(swept.items(), styles, strict=False):
            values = getattr(data, name)
            axis.plot(data.grid, values.max(axis=0), color=colour, linestyle=style, label=source)
            axis.plot(data.grid, values.min(axis=0), color=colour, linestyle=style)
        for x in structure.joint_x:
            axis.axvline(x, color="grey", linewidth=0.6, linestyle=":")
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    for k, name in enumerate(structure.names):
        middle = (structure.x_top[k] + structure.x_bottom[k]) / 2
        axes[0].text(
            middle,
            1.02,
            name.replace(" ", "\n", 1),
            transform=axes[0].get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[2].set_xlabel("x from the nose tip (m); dotted lines are the joints")
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=len(names))
    figure.suptitle(title)
    figure.savefig(path, dpi=130)


def plot_joints(path: Path, structure, flight, swept, title: str) -> None:
    """N, V and M at every joint over the flight."""
    figure = Figure(figsize=(10, 9), layout="constrained")
    axes = figure.subplots(3, 1, sharex=True)
    for axis, values, label in zip(axes, (swept.n, swept.v, swept.m), LABELS, strict=True):
        for j, joint in enumerate(structure.joints):
            axis.plot(flight.t, values[:, j], label=joint.name, linewidth=1.2)
        for mask, colour, text in (
            (flight.capped, "orange", "alpha capped at 15 deg"),
            (flight.on_rail, "grey", "on the rail: axial only, side loads not modelled"),
        ):
            for k, (start, end) in enumerate(load_sweep.intervals(flight.t, mask)):
                once = text if k == 0 else None
                axis.axvspan(start, end, color=colour, alpha=0.2, label=once)
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[2].set_xlabel("time from ignition (s), to the apogee")
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=2, fontsize=9)
    figure.suptitle(title.replace("largest and smallest loads", "loads at the joints"))
    figure.savefig(path, dpi=130)


# -- printout ------------------------------------------------------------------------------------


def spans(t, mask) -> str:
    return " and ".join(f"{a:.2f}-{b:.2f}" for a, b in load_sweep.intervals(t, mask))


def mach_warning(flight) -> str:
    """Empty, or the warning that the flight leaves the subsonic model."""
    mach = np.array([s.mach for s in flight.states])
    fast = mach > MACH_LIMIT
    if not fast.any():
        return ""
    return (
        f"WARNING: Mach above {MACH_LIMIT:g} at t = {spans(flight.t, fast)} s "
        f"(up to {mach.max():.2f}): the subsonic aerodynamic model is not reliable there"
    )


def print_assumptions(structure, flight, gust: float, flown_motor=None) -> None:
    """What the numbers rest on: alpha, its cap, Mach, unchecked joints, and how the structure
    differs from the flight."""
    print(f"ASSUMED alpha = atan({gust:g} m/s gust / air speed), 0 on the rail, capped at 15 deg")
    _print_capped(flight)
    if mach_warning(flight):
        print(mach_warning(flight))
    for note in unchecked_joints(structure):
        print(f"JOINT {note}")
    print("STRUCTURE FILE AGAINST THE FLIGHT (nothing is rescaled; loads use the structure file)")
    for row in load_sweep.mismatches(structure, flight, flown_motor):
        when = row["when"]
        if not np.isnan(row["time_s"]):
            when += f" (t={row['time_s']:.2f}s)"
        print(
            f"  {row['quantity']:27s} {when:36s} file {row['structure']:9.3f}  "
            f"flight {row['flight']:9.3f}  {row['difference_pct']:+.0f}%"
        )
    x, slope = normal_slopes(structure)
    pressure_centre = float(slope @ x / slope.sum())
    for when, propellant in (("full motor", 1.0), ("burnt out", 0.0)):
        w = weights(structure, propellant)
        margin = (pressure_centre - w @ structure.mass_x / w.sum()) / structure.diameters[0]
        low = "  (below 1; negative = unstable)" if margin < 1 else ""
        print(f"STATIC MARGIN of the structure file, {when}: {margin:+.2f} calibres{low}")


def _print_capped(flight) -> None:
    """The samples whose assumed angle of attack was cut to 15 deg."""
    capped = flight.capped
    if not capped.any():
        print("  no sample was capped")
        return
    q = np.array([s.q for s in flight.states])
    lateral = q * flight.alpha_uncapped_deg
    print(
        f"  capped samples: {capped.sum()} of {capped.size}, t = {spans(flight.t, capped)} s, "
        f"uncapped alpha up to {flight.alpha_uncapped_deg[capped].max():.0f} deg, "
        f"q up to {q[capped].max():.0f} Pa"
    )
    free = ~capped & ~flight.on_rail
    if free.any():
        share = lateral[capped].max() / lateral[free].max()
        print(f"  their largest q*alpha even without the cap: {share:.2f} of the largest elsewhere")
    else:
        print(
            "  EVERY sample off the rail is capped: V and M are those of 15 deg, not of this gust"
        )


def print_openings(openings: list[dict]) -> None:
    print("Parachute opening: Cx q Cd A at the speed before opening (infinite mass), errs HIGH.")
    for row in openings:
        governs = "governs" if row["governs"] else "does not govern"
        print(
            f"  {row['parachute']:8s} {row['speed_source']:18s} {row['speed_m_s']:5.1f} m/s  "
            f"q {row['q_pa']:6.0f} Pa  force {row['cord_force_n']:6.0f} N  ({governs})"
        )


def print_worst_cases(structure, study: LoadStudy) -> None:
    by_key = {(r["source"], r["joint"], r["load"]): r for r in study.worst}
    state = script_state(study.top_speed, study.site)
    print("On the rail only N is counted: sideways rail forces are NOT modelled (V = M = 0 there).")
    print(
        f"\nHand-typed comparison case: {study.top_speed:.0f} m/s (q {state.q:.0f} Pa) and "
        f"{study.peak_thrust:.0f} N at once. It is NOT an upper bound."
        "\nWorst case per joint (design = flight and parachute opening):"
    )
    print(f"{'joint':32s} {'load':12s} {'design':>9s} {'flight':>9s} {'chute':>9s} {'typed':>9s}")
    for joint in structure.joints:
        for load in ("tension", "compression", "shear", "moment", "screw", "governing"):
            if ("design", joint.name, load) not in by_key:
                continue
            sources = ("design", "flight", "parachute", COMPARISON)
            found = [by_key[source, joint.name, load] for source in sources]
            design, flown, chute, typed = (f"{row['value']:9.2f}" for row in found)
            # a star after a flight value: that worst case is on the rail
            star = "*" if "ON THE RAIL" in found[1]["case"] else " "
            print(
                f"{joint.name[:32]:32s} {load:12s} {design} {flown}{star}{chute} {typed}  "
                f"{_when(found[0])}"
            )
    print("* flight value found ON THE RAIL (axial only; sideways rail forces not modelled)")


def _when(row: dict) -> str:
    """The moment and the state of a worst case."""
    if not row["case"]:
        return "-"
    if np.isnan(row["time_s"]):
        return row["case"]
    text = (
        f"t={row['time_s']:.2f}s, M={row['mach']:.2f}, q={row['q_pa']:.0f}, "
        f"a={row['alpha_deg']:.1f}, T={row['thrust_n']:.0f}"
    )
    return text + (", ON THE RAIL" if "ON THE RAIL" in row["case"] else "")
