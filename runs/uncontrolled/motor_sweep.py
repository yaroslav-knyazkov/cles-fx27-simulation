"""Every EuRoC motor in the airframe of its type (config/airframe.toml), ISA.

Run from the project folder: python -m runs.uncontrolled.motor_sweep [--model planar] [--monte-carlo]
                                                        [--samples N] [--motors NAME ...]
Writes output/motor_sweep/<model>/. It ranks the motors; choosing one is up to you.
"""

import argparse
import tomllib

import matplotlib

matplotlib.use("Agg")  # write the file, open no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rocket_physics import api  # noqa: E402

from utils.flight import monte_carlo  # noqa: E402
from utils.case.airframe import airframe, airframe_type  # noqa: E402
from utils.case.load_case import MODELS, build_scenario, read_toml  # noqa: E402
from utils.output.results import write_table  # noqa: E402
from utils.paths import CONFIG, OUTPUT  # noqa: E402

SEED = 2026
TARGETS = [3000.0, 9000.0]  # m above ground (EuRoC categories)


def euroc_motors() -> list[str]:
    """Names of the motors whose thrust curve is in data/motors/euroc/."""
    names = sorted(path.stem for path in (CONFIG / "motors").glob("*.toml"))
    return [n for n in names if "/euroc/" in read_toml("motors", n)["curve"]]


def sweep_scenario(name: str, model: str = "point") -> tuple[dict, dict, float]:
    """(scenario, motor, airframe mass) of one motor in its airframe."""
    motor = read_toml("motors", name)
    key = f"{airframe_type(motor)}_{motor['grains']}"
    with (CONFIG / "airframe_masses.toml").open("rb") as file:
        mass = tomllib.load(file)[key]
    scenario = build_scenario(
        rocket={"aero": "openrocket", "dry_mass": mass, **airframe(motor)},
        motor=motor,
        site=read_toml("sites", "euroc"),
        weather=read_toml("weather", "isa"),
        model=model,
        seed=SEED,
        integration={"max_step": monte_carlo.MC_MAX_STEP, "duration": 100.0},
    )
    return scenario, motor, mass


def fly(name: str, samples: int, model: str = "point") -> dict:
    """One row of the table. samples = 0: the nominal flight only."""
    scenario, motor, mass = sweep_scenario(name, model)
    short, result = monte_carlo.to_apogee(scenario, max_step=0.01)  # nominal: full accuracy
    history = api.flight_history(short, result)
    row = {
        "motor": motor["designation"],
        "type": airframe_type(motor),
        "grains": motor["grains"],
        "length_m": round(scenario["rocket"]["length"], 3),
        "liftoff_mass_kg": round(scenario["rocket"]["dry_mass"] + motor["propellant_mass"], 2),
        "rail_exit_m_s": round(result.metrics["rail_exit_speed"], 1),
        "max_mach": round(float(np.max(history.mach)), 2),
        "apogee_m": round(result.metrics["apogee_agl"]),
    }
    if samples:
        study = monte_carlo.run(scenario, mass, samples, max_step=monte_carlo.SWEEP_MAX_STEP)
        values = monte_carlo.apogees(study)
        row["mc_mean_m"] = round(float(values.mean()))
        row["mc_sigma_m"] = round(float(values.std(ddof=1)))
        for target in TARGETS:
            row[f"share_above_{target:.0f}"] = round(float((values > target).mean()), 3)
        row["mc_samples"] = values.size
    return row


def plot(path, rows: list[dict], model: str) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    labels = [f"{r['type']} {r['motor']}" for r in rows]
    heights = [r.get("mc_mean_m", r["apogee_m"]) for r in rows]
    spread = [r["mc_sigma_m"] for r in rows] if "mc_sigma_m" in rows[0] else None
    axis.barh(labels, heights, xerr=spread)
    axis.invert_yaxis()  # highest on top
    for target in TARGETS:
        axis.axvline(target, color="black", linestyle="--")
    kind = "Monte Carlo mean and 1 sigma" if spread else "nominal"
    axis.set_xlabel(f"apogee above ground (m), {kind}")
    axis.set_title(f"EuRoC motor sweep ({model})")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monte-carlo", action="store_true")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--model", choices=MODELS, default="point")
    parser.add_argument("--motors", nargs="+", help="only these (names in config/motors/)")
    arguments = parser.parse_args()
    samples = arguments.samples if arguments.monte_carlo else 0

    rows = []
    for name in arguments.motors or euroc_motors():
        rows.append(fly(name, samples, arguments.model))
        print(f"{len(rows):2d} {name}: {rows[-1]['apogee_m']} m", flush=True)
    rows.sort(key=lambda row: row["apogee_m"], reverse=True)

    folder = OUTPUT / "motor_sweep" / arguments.model
    folder.mkdir(parents=True, exist_ok=True)
    file_name = "sweep_monte_carlo" if samples else "sweep"
    write_table(folder / f"{file_name}.csv", rows)
    plot(folder / f"{file_name}.png", rows, arguments.model)

    print("  ".join(rows[0]))
    for row in rows:
        print("  ".join(f"{value!s:>{len(key)}}" for key, value in row.items()))
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
