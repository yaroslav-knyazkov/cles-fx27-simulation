"""Internal loads (axial N, shear V, bending M) along the rocket over a simulated flight.

Run from the project folder: python -m runs.post_processing.loads cs1 --structure example [--gust 10]
Writes output/<case>/<model>/loads/.

The structure comes from config/structure/<name>.toml; the flight only gives the state (q, Mach,
thrust, propellant left, altitude, brake opening). The angle of attack is ASSUMED from the gust
(utils/post_processing/load_sweep.py). On the rail only the axial force is real (sideways rail forces are not
modelled: V = M = 0); a worst case found there is marked ON THE RAIL. The script's
hand-typed case takes the flight's own top speed and peak thrust together with a design angle; it
is a COMPARISON, not an upper bound (behind the thrust point the flight can exceed it).
"""

import argparse

import numpy as np
from matplotlib.figure import Figure  # a figure object, no window
from rocket_physics import api

from utils.post_processing import load_sweep
from utils.case.load_case import load_case, read_toml
from utils.post_processing.load_forces import (
    load_structure,
    normal_slopes,
    script_state,
    unchecked_joints,
    weights,
)
from utils.output.results import run_folder, write_csv, write_table

GUST = 10.0  # m/s, sideways, ASSUMED
DESIGN_ALPHA = 10.0  # deg, the script's default design angle
MACH_LIMIT = 0.8  # above it the subsonic aerodynamic model is not reliable
COMPARISON = "hand-typed case (not a bound)"


def plot_envelope(path, structure, swept: dict, title: str) -> None:
    """Largest and smallest N, V, M at every position, for each set of cases."""
    figure = Figure(figsize=(10, 10), layout="constrained")
    axes = figure.subplots(3, 1, sharex=True)
    labels = ["axial force N (N), + tension", "shear force V (N)", "bending moment M (N m)"]
    styles = [("C0", "-"), ("C3", "--"), ("C2", ":")]
    for axis, name, label in zip(axes, ("grid_n", "grid_v", "grid_m"), labels, strict=True):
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


def plot_joints(path, structure, flight, swept, title: str) -> None:
    """N, V and M at every joint over the flight."""
    figure = Figure(figsize=(10, 9), layout="constrained")
    axes = figure.subplots(3, 1, sharex=True)
    labels = ["axial force N (N), + tension", "shear force V (N)", "bending moment M (N m)"]
    for axis, values, label in zip(axes, (swept.n, swept.v, swept.m), labels, strict=True):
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
    figure.suptitle(title)
    figure.savefig(path, dpi=130)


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


def mach_warning(flight) -> str:
    """Empty, or the warning that the flight leaves the subsonic model."""
    mach = np.array([s.mach for s in flight.states])
    fast = mach > MACH_LIMIT
    if not fast.any():
        return ""
    spans = " and ".join(
        f"{start:.2f}-{end:.2f}" for start, end in load_sweep.intervals(flight.t, fast)
    )
    return (
        f"WARNING: Mach above {MACH_LIMIT:g} at t = {spans} s (up to {mach.max():.2f}): "
        "the subsonic aerodynamic model is not reliable there"
    )


def print_assumptions(structure, flight, swept, gust: float, flown_motor=None) -> None:
    """What the numbers rest on: alpha, its cap, Mach, unchecked joints, and how the structure
    differs from the flight."""
    q = np.array([s.q for s in flight.states])
    print(f"ASSUMED alpha = atan({gust:g} m/s gust / air speed), 0 on the rail, capped at 15 deg")
    capped = flight.capped
    if capped.any():
        lateral = q * flight.alpha_uncapped_deg
        free = ~capped & ~flight.on_rail
        when = load_sweep.intervals(flight.t, capped)
        spans = " and ".join(f"{start:.2f}-{end:.2f}" for start, end in when)
        print(
            f"  capped samples: {capped.sum()} of {capped.size}, t = {spans} s, "
            f"uncapped alpha up to "
            f"{flight.alpha_uncapped_deg[capped].max():.0f} deg, q up to {q[capped].max():.0f} Pa"
        )
        if free.any():
            print(
                f"  their largest q*alpha even without the cap: "
                f"{lateral[capped].max() / lateral[free].max():.2f} of the largest elsewhere"
            )
        else:
            print("  EVERY sample off the rail is capped: V and M are those of 15 deg, not of "
                  "this gust")
    else:
        print("  no sample was capped")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--structure", required=True, help="config/structure/<name>.toml")
    parser.add_argument("--gust", type=float, default=GUST, help="sideways gust, m/s (assumed)")
    parser.add_argument("--design-angle", type=float, default=DESIGN_ALPHA, help="deg")
    arguments = parser.parse_args()
    try:
        load_sweep.check_gust(arguments.gust)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= arguments.design_angle <= load_sweep.ALPHA_LIMIT_DEG:
        parser.error("--design-angle must be between 0 and 15 deg, the range of the model")

    structure = load_structure(arguments.structure)
    motor = read_toml("motors", read_toml("cases", arguments.case)["motor"])
    scenario = load_case(arguments.case)
    result = api.run_simulation("flight", scenario)
    history = api.flight_history(scenario, result)
    flight = load_sweep.flight_states(result, history, arguments.gust)

    swept = load_sweep.sweep(structure, flight.states)
    parachute = load_sweep.parachute_cases(structure, result, history)
    top_speed = max(s.air_speed for s in flight.states)
    peak_thrust = max(s.thrust for s in flight.states)
    site = float(flight.states[0].altitude)
    envelope = load_sweep.normal_envelope(
        structure, top_speed, arguments.design_angle, peak_thrust, site
    )
    if any(s.brake_opening > 0 for s in flight.states):
        envelope += load_sweep.brake_envelope(
            structure, top_speed, arguments.design_angle, peak_thrust, site
        )
    parachute_swept = load_sweep.sweep(structure, parachute)
    envelope_swept = load_sweep.sweep(structure, envelope)

    in_flight = load_sweep.flight_cases(flight)
    design_cases = in_flight + parachute
    design = load_sweep.join(swept, parachute_swept)
    design_times = list(flight.t) + [np.nan] * len(parachute)
    rows = [
        *load_sweep.worst_rows(structure, "flight", in_flight, flight.t, swept),
        *load_sweep.worst_rows(structure, "parachute", parachute, None, parachute_swept),
        *load_sweep.worst_rows(structure, "design", design_cases, design_times, design),
        *load_sweep.worst_rows(structure, COMPARISON, envelope, None, envelope_swept),
    ]

    folder = run_folder(arguments.case, scenario["dynamics"], "loads")
    write_table(folder / "worst_case.csv", rows)
    columns = time_columns(structure, flight, swept, arguments.gust)
    write_csv(folder / "loads_over_time.csv", columns)
    write_table(folder / "screw_study.csv", load_sweep.screw_study(structure, [design]))
    rail_stress, other_stress = (
        load_sweep.peak_stress(structure, [case.solve(structure) for case in cases])
        for cases in (
            [c for c, rail in zip(in_flight, flight.on_rail, strict=True) if rail],
            [c for c, rail in zip(in_flight, flight.on_rail, strict=True) if not rail] + parachute,
        )
    )
    write_table(
        folder / "section_stress.csv",
        [
            {
                "section": name,
                "max_screening_stress_mpa": max(on, off) / 1e6,
                "on_the_rail": int(on > off),
            }
            for name, on, off in zip(structure.names, rail_stress, other_stress, strict=True)
        ],
    )
    write_table(folder / "mismatch.csv", load_sweep.mismatches(structure, flight, motor))
    openings = load_sweep.parachute_table(structure, parachute, parachute_swept)
    write_table(folder / "parachute.csv", openings)
    sets = {
        f"flight, gust {arguments.gust:g} m/s": swept,
        "parachute opening (errs high)": parachute_swept,
        f"{COMPARISON}, {arguments.design_angle:g} deg": envelope_swept,
    }
    title = f"{arguments.case}, structure '{arguments.structure}': largest and smallest loads"
    if arguments.structure == "example":
        title += "\nEXAMPLE STRUCTURE (placeholder values, not FX27)"
    if mach_warning(flight):
        title += f"\nMach above {MACH_LIMIT:g} in this flight: subsonic model not reliable"
    plot_envelope(folder / "envelope.png", structure, sets, title)
    plot_joints(
        folder / "joints.png",
        structure,
        flight,
        swept,
        title.replace("largest and smallest loads", "loads at the joints"),
    )

    print_assumptions(structure, flight, swept, arguments.gust, motor)
    print_openings(openings)
    print(
        "On the rail only N is counted: sideways rail forces are NOT modelled (V = M = 0 there)."
    )
    print_summary(structure, rows, top_speed, peak_thrust, site)
    print(f"wrote {folder}")


def print_openings(openings: list[dict]) -> None:
    print("Parachute opening: Cx q Cd A at the speed before opening (infinite mass), errs HIGH.")
    for row in openings:
        governs = "governs" if row["governs"] else "does not govern"
        print(
            f"  {row['parachute']:8s} {row['speed_source']:18s} {row['speed_m_s']:5.1f} m/s  "
            f"q {row['q_pa']:6.0f} Pa  force {row['cord_force_n']:6.0f} N  ({governs})"
        )


def print_summary(structure, rows, top_speed, peak_thrust, site) -> None:
    by_key = {(r["source"], r["joint"], r["load"]): r for r in rows}
    state = script_state(top_speed, site)
    print(
        f"\nHand-typed comparison case: {top_speed:.0f} m/s (q {state.q:.0f} Pa) and "
        f"{peak_thrust:.0f} N at once. It is NOT an upper bound."
        "\nWorst case per joint (design = flight and parachute opening):"
    )
    print(f"{'joint':32s} {'load':12s} {'design':>9s} {'flight':>9s} {'chute':>9s} {'typed':>9s}")
    for joint in structure.joints:
        for load in ("tension", "compression", "shear", "moment", "screw", "governing"):
            if ("design", joint.name, load) not in by_key:
                continue
            values = [
                by_key[(source, joint.name, load)]["value"]
                for source in ("design", "flight", "parachute", COMPARISON)
            ]
            row = by_key[("design", joint.name, load)]
            if not row["case"]:
                when = "-"
            elif np.isnan(row["time_s"]):
                when = row["case"]
            else:
                when = (
                    f"t={row['time_s']:.2f}s, M={row['mach']:.2f}, q={row['q_pa']:.0f}, "
                    f"a={row['alpha_deg']:.1f}, T={row['thrust_n']:.0f}"
                )
                if "ON THE RAIL" in row["case"]:
                    when += ", ON THE RAIL"
            # a star after a flight value: that worst case is on the rail
            star = "*" if "ON THE RAIL" in by_key[("flight", joint.name, load)]["case"] else " "
            design, flown, chute, typed = (f"{value:9.2f}" for value in values)
            print(f"{joint.name[:32]:32s} {load:12s} {design} {flown}{star}{chute} {typed}  {when}")
    print("* flight value found ON THE RAIL (axial only; sideways rail forces not modelled)")


if __name__ == "__main__":
    main()
