"""Fly controller A (laws C1, C2, C3) on a case: the nominal flight and a Monte Carlo.

Run from the project folder:
    python -m runs.controller_airbrake.controller cs1 [--law C1|C2|C3|all] [--monte-carlo] [--samples N]
                                  [--controller NAME] [--drag split|linearised] [--model planar]
The controller settings are config/controllers/<name>.toml (default: the case's `controller`, or
"default"). Writes output/<case>/<model>/controller/<name>_<drag>/.

Plant A is the library's flight, point mass or 2D (sampled in the Monte Carlo), with the library's sensors and
VerticalFilter. The prediction plant is M1 (point mass), D2 (split) or D1 (linearised), E1 (ISA),
W1 (no wind), always with nominal data. Every law and the uncontrolled flight see the same
samples and sensor seeds.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")  # write the file, open no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rocket_physics import api  # noqa: E402
from rocket_physics.models.registry import ModelRegistry, register_builtin_adapters  # noqa: E402
from rocket_physics.simulations.flight import run_flight_from_scenario  # noqa: E402

from utils.flight import monte_carlo  # noqa: E402
from utils.flight.coast import Coast, Table, flight_states, linearised_body  # noqa: E402
from utils.controller_airbrake.controllers import LAWS, PETAL_ANGLE  # noqa: E402
from utils.case.load_case import (  # noqa: E402
    add_model_option,
    airframe_mass,
    load_case,
    read_toml,
)
from utils.output.results import run_folder, write_csv, write_table  # noqa: E402
from utils.case.target import target_apogee  # noqa: E402
from utils.case.uncertainty import add_uncertainties  # noqa: E402
from runs.controller_airbrake.brake_area import first_allowed, state_at  # noqa: E402

WORKERS = 2
# How close the nominal flight with ideal sensors ends to the target (m), checked by the tests.
NOMINAL_TOLERANCE = {"C1": 2.0, "C2": 2.0, "C3": 2.0}

REGISTRY = ModelRegistry()
register_builtin_adapters(REGISTRY)


def make_setup(
    case_name: str,
    controller_name: str,
    target: float | None = None,
    drag: str | None = None,
    model: str | None = None,
) -> dict:
    """Everything that is the same for all flights: nominal data only."""
    case = read_toml("cases", case_name)
    settings = read_toml("controllers", controller_name)
    if drag is not None:
        settings["drag"] = drag
    rules = case["airbrake_rules"]
    scenario = load_case(case_name, model)
    if "airbrake" not in scenario:
        raise ValueError(f"config/cases/{case_name}.toml names no airbrake")
    scenario["control"] = {
        "law": "open-loop",  # the law is ours, given to the flight as `controller`
        "sample_rate_hz": settings["rate_hz"],
        "latency": settings["latency_s"],
        "gains": {"start_time": scenario["motor"]["burn_time"]},
        "accelerometer": settings["accelerometer"],
        "barometer": settings["barometer"],
    }
    scenario, nominal = monte_carlo.to_apogee(scenario)
    # Shorter than for the uncontrolled study: every controlled step costs time. `fly` checks
    # that each flight still reaches its apogee.
    scenario["integration"]["duration"] = 1.2 * nominal.metrics["apogee_time"] + 3.0

    states = flight_states(nominal, scenario)
    first = first_allowed(states, scenario["motor"]["burn_time"], rules)
    if first is None:
        raise ValueError(f"the nominal flight never reaches the opening height of {rules}")
    coast = Coast(scenario)
    start_state = state_at(states, first)
    # Horizontal speed over height, from burnout to the apogee of the nominal flight.
    k = int(np.searchsorted(states["t"], scenario["motor"]["burn_time"]))
    top = int(np.argmax(states["h"]))
    body = None
    if settings["drag"] == "linearised":
        body = linearised_body(coast, coast.mach(*start_state))
    elif settings["drag"] != "split":
        raise ValueError(f"drag must be 'split' or 'linearised', got {settings['drag']!r}")
    if settings["horizontal_speed"] == "zero":
        vx = (np.array([0.0, 1.0]), np.zeros(2))
    else:
        vx = (states["h"][k : top + 1], states["vx"][k : top + 1])

    if target is None:
        target = target_apogee(case_name, scenario["dynamics"])
    return {
        "case": case_name,
        "name": controller_name,
        "settings": settings,
        "scenario": scenario,
        "target": float(target),
        "coast": coast,
        "vx": Table(*vx, 1.0),
        "start_state": start_state,
        "min_height": rules.get("min_height", 0.0),
        "body": body,
    }


def make_law(setup: dict, law: str):
    """A new controller (they remember their petals)."""
    settings = setup["settings"]
    if law not in setup.setdefault("laws", {}):  # the tables of C1 are computed once
        options = {}
        if law == "C2":
            names = ["k_p", "k_d", "k_p_factor", "k_d_factor"]
            options = {name: settings[name] for name in names if name in settings}
        if law == "C3":
            options = {"bisections": settings["bisections"]}
        setup["laws"][law] = LAWS[law](
            setup["coast"],
            setup["target"],
            setup["vx"],
            rate_hz=settings["rate_hz"],
            latency=settings["latency_s"],
            start_state=setup["start_state"],
            min_height=setup["min_height"],
            body=setup["body"],
            **options,
        )
    controller = setup["laws"][law]
    controller.reset()
    return controller


def fly(setup: dict, law: str, scenario: dict, keep: bool = False) -> dict:
    """One library flight of `scenario` under `law` ("none": the brake stays closed)."""
    validated = api.validate(scenario)
    controller, timed, seconds = None, None, []
    steps_before = setup["coast"].steps
    if law != "none":
        controller = make_law(setup, law)
        steps_before = setup["coast"].steps  # not the steps spent on the tables and gains

        def timed(estimate):
            start = time.perf_counter()
            command = controller(estimate)
            seconds.append(time.perf_counter() - start)
            return command

    result = run_flight_from_scenario(validated, REGISTRY, controller=timed)
    states = flight_states(result, scenario)
    top = int(np.argmax(states["h"]))
    if top == states["h"].size - 1:
        raise RuntimeError("still climbing at the end of the flight: raise integration.duration")
    apogee = result.apogee_agl[0]
    flight = {"apogee_m": apogee, "error_m": apogee - setup["target"]}
    if law == "none":
        burnout = int(np.searchsorted(states["t"], scenario["motor"]["burn_time"]))
        full = Coast(scenario).apogee(*state_at(states, burnout), command=1.0)
        flight["apogee_full_brake_m"] = full
        return flight

    aux = result.trajectory.aux
    extension = aux["airbrake_extension"][0][: top + 1]
    speed_up = states["vz"]
    used = np.isfinite(aux["estimated_speed"][0]) & (states["t"] >= scenario["motor"]["burn_time"])
    used[top + 1 :] = False
    flight |= {
        "petal_movement": float(np.abs(np.diff(extension)).sum()),
        "speed_rms_m_s": float(np.sqrt(np.mean((aux["estimated_speed"][0] - speed_up)[used] ** 2))),
        "height_rms_m": float(
            np.sqrt(np.mean((aux["estimated_height"][0] - states["h"])[used] ** 2))
        ),
        "steps_per_call": (setup["coast"].steps - steps_before) / max(len(seconds), 1),
        "seconds": seconds,
    }
    if keep:  # for the plots
        flight["t"] = states["t"][: top + 1]
        flight["true"] = {"h": states["h"][: top + 1], "vz": speed_up[: top + 1]}
        names = ["estimated_height", "estimated_speed", "control_command", "airbrake_extension"]
        flight["aux"] = {name: aux[name][0][: top + 1] for name in names}
        flight["log"] = list(controller.log)
        flight["predicted"] = [
            controller.predict(h, vx, vz, delta, command)
            for _, h, vx, vz, delta, command in controller.log
        ]
    return flight


def fly_sample(setup: dict, laws: list[str], index: int) -> dict:
    """Sample `index` flown without control and under every law."""
    if "dispersed" not in setup:
        setup["dispersed"] = api.validate(
            add_uncertainties(setup["scenario"], airframe_mass(setup["case"]))
        )
    sample = api.monte_carlo_sample(setup["dispersed"], index).model_dump(mode="json")
    wind = sample["environment"]["wind"]["params"]
    aero = sample["rocket"]["aero"]["params"]["cx"]
    inputs = {
        "sample": index,
        "wind_m_s": wind["speed_m_s"],
        "wind_from_deg": wind["direction_from_deg"],
        "drag_factor": aero[100] / setup["scenario"]["rocket"]["aero"]["params"]["cx"][100],
    }
    flights = {law: fly(setup, law, sample) for law in ["none", *laws]}
    return {"inputs": inputs, **flights}


_WORKER = {}


def _start_worker(arguments: tuple) -> None:
    _WORKER["setup"] = make_setup(*arguments)


def _fly_in_worker(job: tuple) -> dict:
    laws, index = job
    return fly_sample(_WORKER["setup"], laws, index)


def monte_carlo_flights(
    setup: dict, laws: list[str], samples: int, workers: int = WORKERS
) -> list[dict]:
    if workers == 1:
        return [fly_sample(setup, laws, index) for index in range(samples)]
    arguments = (setup["case"], setup["name"], setup["target"], setup["settings"]["drag"])
    arguments += (setup["scenario"]["dynamics"],)
    jobs = [(laws, index) for index in range(samples)]
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(arguments,)) as pool:
        return list(pool.map(_fly_in_worker, jobs))


def statistics(setup: dict, law: str, flights: list[dict]) -> list[dict]:
    """Rows of Table 14 for one law: all flights, and those a brake can bring to the target."""
    target = setup["target"]
    free = np.array([f["none"]["apogee_m"] for f in flights])
    full = np.array([f["none"]["apogee_full_brake_m"] for f in flights])
    groups = {"all": np.ones(free.size, bool), "reachable": (free >= target) & (full <= target)}
    rows = []
    for name, chosen in groups.items():
        picked = [f[law] for f, keep in zip(flights, chosen, strict=True) if keep]
        error = np.array([p["error_m"] for p in picked])
        row = {
            "setup": "M1-D1-E1-W1" if setup["settings"]["drag"] == "linearised" else "M1-D2-E1-W1",
            "law": law,
            "flights": name,
            "n": len(picked),
            "mean_error_m": float(error.mean()) if picked else np.nan,
            "std_m": float(error.std(ddof=1)) if len(picked) > 1 else np.nan,
            "largest_error_m": float(np.abs(error).max()) if picked else np.nan,
            "within_30_m": float((np.abs(error) <= 30.0).mean()) if picked else np.nan,
        }
        if law != "none":
            seconds = np.concatenate([p["seconds"] for p in picked]) if picked else [np.nan]
            movement = np.mean([p["petal_movement"] for p in picked]) if picked else np.nan
            row |= {
                "median_ms": float(np.median(seconds) * 1e3),
                "worst_ms": float(np.max(seconds) * 1e3),
                "petal_movement": float(movement),
                "petal_movement_deg": float(movement * PETAL_ANGLE),
                "steps_per_call": float(np.mean([p["steps_per_call"] for p in picked] or [np.nan])),
                "speed_rms_m_s": float(np.mean([p["speed_rms_m_s"] for p in picked] or [np.nan])),
            }
        else:
            row |= dict.fromkeys(
                ["median_ms", "worst_ms", "petal_movement", "petal_movement_deg",
                 "steps_per_call", "speed_rms_m_s"], np.nan
            )
        row["share_target_above_free"] = float((free < target).mean())
        row["share_full_brake_not_enough"] = float((full > target).mean())
        rows.append(row)
    return rows


def plot_flight(path, flight: dict, target: float, title: str) -> None:
    t, true, aux = flight["t"], flight["true"], flight["aux"]
    figure, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    axes[0].plot(t, true["h"], label="true")
    axes[0].plot(t, aux["estimated_height"], "--", label="estimated")
    axes[0].axhline(target, color="black", linewidth=1, label="target")
    axes[0].set_ylabel("height (m)")
    axes[1].plot(t, true["vz"], label="true")
    axes[1].plot(t, aux["estimated_speed"], "--", label="estimated")
    axes[1].set_ylabel("speed up (m/s)")
    axes[2].step(t, aux["control_command"], where="post", label="commanded")
    axes[2].plot(t, aux["airbrake_extension"], label="actual")
    axes[2].set_ylabel("extension")
    if flight["log"]:
        times = [row[0] for row in flight["log"]]
        axes[3].plot(times, flight["predicted"], label="predicted with the command")
    axes[3].axhline(target, color="black", linewidth=1, label="target")
    axes[3].axhline(flight["apogee_m"], color="gray", linestyle=":", label="apogee reached")
    axes[3].set_ylabel("apogee (m)")
    axes[3].set_xlabel("time after ignition (s)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(loc="best")
    axes[0].set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_errors(path, flights: list[dict], laws: list[str], title: str) -> None:
    """Apogee error of every law against the apogee the flight would have without control."""
    free = [f["none"]["apogee_m"] for f in flights]
    figure, axes = plt.subplots(len(laws), 1, figsize=(8, 3 * len(laws)), sharex=True)
    for axis, law in zip(np.atleast_1d(axes), laws, strict=True):
        axis.scatter(free, [f[law]["error_m"] for f in flights], s=8)
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_ylabel(f"{law}: apogee - target (m)")
        axis.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_title(title)
    np.atleast_1d(axes)[-1].set_xlabel("apogee without control (m)")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def run_single(setup: dict, laws: list[str], folder) -> None:
    rows = []
    for law in laws:
        flight = fly(setup, law, setup["scenario"], keep=True)
        title = f"{setup['case']} {law} ({setup['name']}): error {flight['error_m']:+.1f} m"
        plot_flight(folder / f"flight_{law}.png", flight, setup["target"], title)
        keys = ["apogee_m", "error_m", "petal_movement", "speed_rms_m_s", "height_rms_m"]
        rows.append({"law": law, "target_m": setup["target"]} | {k: flight[k] for k in keys})
        print(
            f"{law}: apogee {flight['apogee_m']:.1f} m, error {flight['error_m']:+.1f} m, "
            f"petal movement {flight['petal_movement']:.2f}, "
            f"speed rms {flight['speed_rms_m_s']:.2f} m/s"
        )
    write_table(folder / "single.csv", rows)


def run_study(setup: dict, laws: list[str], samples: int, workers: int, folder) -> None:
    start = time.perf_counter()
    flights = monte_carlo_flights(setup, laws, samples, workers)
    columns = {key: [f["inputs"][key] for f in flights] for key in flights[0]["inputs"]}
    for key in ["apogee_m", "apogee_full_brake_m"]:
        columns[f"none_{key}"] = [f["none"][key] for f in flights]
    for law in laws:
        for key in ["apogee_m", "error_m", "petal_movement", "speed_rms_m_s", "height_rms_m"]:
            columns[f"{law}_{key}"] = [f[law][key] for f in flights]
    write_csv(folder / "monte_carlo.csv", columns)
    table = [row for law in ["none", *laws] for row in statistics(setup, law, flights)]
    write_table(folder / "table14.csv", table)
    title = f"{setup['case']}: {samples} flights, sensors '{setup['name']}'"
    plot_errors(folder / "errors.png", flights, laws, title)
    print(f"{samples} samples in {time.perf_counter() - start:.0f} s")
    for row in table:
        print(
            "  ".join(
                f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--law", choices=[*LAWS, "all"], default="all")
    parser.add_argument("--monte-carlo", action="store_true")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--controller", help="name in config/controllers/")
    parser.add_argument("--drag", choices=["split", "linearised"])
    add_model_option(parser)
    arguments = parser.parse_args()

    case = read_toml("cases", arguments.case)
    name = arguments.controller or case.get("controller", "default")
    setup = make_setup(arguments.case, name, drag=arguments.drag, model=arguments.model)
    laws = list(LAWS) if arguments.law == "all" else [arguments.law]
    model = setup["scenario"]["dynamics"]
    drag = setup["settings"]["drag"]
    folder = run_folder(arguments.case, model, f"controller/{name}_{drag}")

    print(f"target {setup['target']:.1f} m")
    run_single(setup, laws, folder)
    if arguments.monte_carlo:
        run_study(setup, laws, arguments.samples, arguments.workers, folder)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
