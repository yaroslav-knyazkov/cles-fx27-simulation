"""Uncontrolled flight of a case: the nominal flight and a Monte Carlo of the apogee.

Run from the project folder: python -m runs.uncontrolled.flight cs1 [--model planar] [--samples N]
Writes output/<case>/<model>/uncontrolled/.
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # write the file, open no window

import matplotlib.pyplot as plt  # noqa: E402
from rocket_physics import api  # noqa: E402

from utils.flight import monte_carlo  # noqa: E402
from utils.case.load_case import (  # noqa: E402
    add_model_option,
    airframe_mass,
    load_case,
    read_toml,
)
from utils.output.results import run_folder, write_csv, write_table  # noqa: E402
from utils.case.target import target_from_rule  # noqa: E402


def plot_histogram(path, values, lines: dict, title: str) -> None:
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(values, bins=40)
    for (label, height), style in zip(lines.items(), ["-", "--", ":"], strict=False):
        axis.axvline(height, color="black", linestyle=style, label=f"{label} {height:.0f} m")
    axis.set_title(title)
    axis.set_xlabel("apogee above ground (m)")
    axis.set_ylabel("flights")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--samples", type=int, default=500)
    add_model_option(parser)
    arguments = parser.parse_args()

    case = read_toml("cases", arguments.case)
    scenario = load_case(arguments.case, arguments.model)
    if scenario["dynamics"] == "planar":  # without a parachute: stop after the apogee
        nominal = monte_carlo.to_apogee(scenario, max_step=0.01)[1].metrics
    else:
        nominal = api.run_simulation("flight", scenario).metrics
    step = case.get("monte_carlo_max_step", monte_carlo.MC_MAX_STEP)
    mass = airframe_mass(arguments.case)
    result = monte_carlo.run(scenario, mass, arguments.samples, max_step=step)
    values = monte_carlo.apogees(result)

    statistics = monte_carlo.apogee_statistics(values)
    target = target_from_rule(case["target_apogee"], statistics["mean"], case.get("max_apogee"))
    summary = {
        "nominal_apogee_m": nominal["apogee_agl"],
        "nominal_rail_exit_m_s": nominal["rail_exit_speed"],
        **{f"{name}_m": value for name, value in statistics.items()},
        "target_apogee_m": target,
        "share_above_target": float((values > target).mean()),
    }
    lines = {"mean": statistics["mean"], "target": target}
    if "max_apogee" in case:
        ceiling = case["max_apogee"]
        summary["ceiling_m"] = ceiling
        summary["share_above_ceiling"] = float((values > ceiling).mean())
        lines["ceiling"] = ceiling
    summary["samples"] = result.samples
    summary["failed"] = len(result.failed)
    summary["seed"] = result.seed

    folder = run_folder(arguments.case, scenario["dynamics"], "uncontrolled")
    write_table(folder / "summary.csv", [summary])
    write_csv(
        folder / "samples.csv",
        {
            **result.inputs,
            "apogee_agl_m": result.metrics["apogee_agl"],
            "max_mach": result.metrics["max_mach"],
            "rail_exit_speed_m_s": result.metrics["rail_exit_speed"],
        },
    )
    failures = [{"sample": f.index, "reason": f.reason} for f in result.failed]
    (folder / "failed.csv").unlink(missing_ok=True)
    if failures:
        write_table(folder / "failed.csv", failures)
    title = f"{arguments.case}: {result.samples} uncontrolled flights"
    plot_histogram(folder / "apogee.png", values, lines, title)

    for name, value in summary.items():
        print(f"{name:24s} {value:.3f}" if isinstance(value, float) else f"{name:24s} {value}")
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
