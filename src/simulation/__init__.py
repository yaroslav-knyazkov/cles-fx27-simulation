"""simulation-3: an example rocket launch run against `rocket_physics` (rocket-physics-2).

Per rocket-physics-2's own architecture (no CLI inside that package -- "all runnable code lives
in fx27"), this is where a scenario actually gets validated and run. `main()` loads
`example_launch.toml` (a small single-stage, point-mass/M1 scenario: linearized aero,
constant-magnitude flat-Earth gravity, a 5-sample thrust curve), runs the built-in "flight"
simulation through the package's public API (`rocket_physics.api`), and prints a short report.
"""

from __future__ import annotations

import tomllib
from importlib import resources
from typing import Any

from rocket_physics import api
from rocket_physics.types.results import SimulationResult


def load_example_scenario() -> dict[str, Any]:
    """Read `example_launch.toml`, shipped next to this module, as a plain dict."""
    toml_path = resources.files(__package__) / "example_launch.toml"
    with toml_path.open("rb") as f:
        return tomllib.load(f)


def run_example_launch() -> SimulationResult:
    """Validate + run the example scenario, return the raw `SimulationResult`."""
    config = load_example_scenario()
    scenario = api.validate(config)
    return api.run_simulation("flight", scenario)


def _print_report(result: SimulationResult) -> None:
    metrics = result.metrics
    apogee_m = metrics["apogee"]
    apogee_t = metrics["apogee_time"]
    burnout_events = [e for e in result.events.events if e.kind == "burnout"]
    ground_events = [e for e in result.events.events if e.kind == "ground_impact"]

    print("rocket_physics example launch -- simulation-3")
    print("-" * 46)
    print("  dynamics model      : point-mass (M1)")
    print(f"  apogee altitude     : {apogee_m:8.1f} m")
    print(f"  apogee time         : {apogee_t:8.2f} s")
    if burnout_events:
        print(f"  burnout time        : {burnout_events[0].time:8.2f} s")
    if ground_events:
        print(f"  ground impact time  : {ground_events[0].time:8.2f} s")
    print(
        f"  provenance (schema) : v{result.provenance.schema_version}, "
        f"seed={result.provenance.seed}"
    )
    print(f"  model selection     : {dict(result.provenance.model_selection)}")


def main() -> None:
    result = run_example_launch()
    _print_report(result)


if __name__ == "__main__":
    main()
