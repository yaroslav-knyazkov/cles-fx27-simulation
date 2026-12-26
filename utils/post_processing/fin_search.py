"""The steps of runs/post_processing/fin_sizing.py: grid, refinement, planar flights, short list."""

import math
from dataclasses import dataclass

import numpy as np

from utils.case.load_case import load_case, read_toml
from utils.case.mass_layout import MassModel
from utils.flight.parallel import WORKERS, run_jobs
from utils.post_processing import design_search, fin_models
from utils.post_processing.fin_cfd import CfdFin
from utils.post_processing.fin_flight import FINE_STEP, Analysis, analyse, planar
from utils.post_processing.fin_settings import acceptance, load_settings

LABELS = ["best", "alt1", "alt2"]


@dataclass(frozen=True)
class Problem:
    """A case with its present fin."""

    case: str
    rocket: str  # config/rockets/<rocket>.toml; CFD files are checked against it
    settings: dict  # config/design/fins.toml
    model: MassModel
    scenario: dict
    present: dict  # design values of the present fin
    base: Analysis  # of the present fin
    ceiling: float | None  # m above ground

    @property
    def geometry(self) -> dict:
        return self.scenario["rocket"]["geometry"]

    def design(self, values: dict) -> dict:
        return fin_models.design_scenario(self.scenario, self.model, values)


def load_problem(case: str) -> Problem:
    settings = load_settings()
    model = fin_models.load_mass_model(case)
    scenario = load_case(case, model="point")
    present = design_search.design_values(scenario["rocket"]["geometry"])
    design = fin_models.design_scenario(scenario, model, present)
    base = analyse(design, settings, max_step=FINE_STEP)
    files = read_toml("cases", case)
    ceiling = files.get("max_apogee")
    return Problem(case, files["rocket"], settings, model, scenario, present, base, ceiling)


def result_row(
    variant: str, design: dict, model: MassModel, found: Analysis, settings: dict
) -> dict:
    """A row of grid.csv and candidates.csv."""
    geometry = design["rocket"]["geometry"]
    fins = geometry["fins"]
    values = found.values
    return {
        "variant": variant,
        "semispan_m": fins["semispan"],
        "root_chord_m": fins["root_chord"],
        "tip_chord_m": fins["tip_chord"],
        "sweep_m": fins["sweep_length"],
        "thickness_m": fins["thickness"],
        # past the root trailing edge, which is at the end of the motor tube
        "tip_overhang_m": max(fins["sweep_length"] + fins["tip_chord"] - fins["root_chord"], 0.0),
        "airframe_mass_kg": model.airframe(geometry).mass,  # without motor, like dry_mass
        "apogee_agl_m": found.apogee,
        **values,
        "failed": " ".join(acceptance(values, settings["criterion"])),
    }


# -- the grid ------------------------------------------------------------------------------------


def axis_values(axis: dict, divide: int = 1) -> np.ndarray:
    step = axis["step"] / divide
    count = math.floor((axis["upper"] - axis["lower"]) / step + 1e-9)  # never past upper
    return np.round(axis["lower"] + step * np.arange(count + 1), 6)


def around(value: float, axis: dict, divide: int) -> list[float]:
    """Finer values within one grid step of `value`, inside the bounds."""
    fine = axis_values(axis, divide)
    return [float(v) for v in fine if abs(v - value) <= axis["step"] + 1e-9]


def passing(rows: list[dict]) -> list[dict]:
    """The designs that fail nothing, highest first."""
    return sorted((r for r in rows if not r["failed"]), key=lambda r: -r["apogee_agl_m"])


def _evaluate(job: tuple) -> dict:
    """One grid point, in a worker process."""
    problem, variant, semispan, root_chord = job
    values = fin_models.fin_values(problem.geometry, variant, semispan, root_chord)
    design = problem.design(values)
    found = analyse(
        design,
        problem.settings,
        max_step=problem.settings["grid"]["max_step"],
        duration=problem.base.apogee_time + 2.5,
    )
    return result_row(variant["name"], design, problem.model, found, problem.settings)


def search_grid(problem: Problem) -> list[dict]:
    """grid.csv: the grid of every variant, then finer around the best of the two best variants."""
    settings = problem.settings
    grid = settings["grid"]

    def evaluate(stage: str, designs: list[tuple]) -> list[dict]:
        jobs = [(problem, *design) for design in designs]
        rows = run_jobs(_evaluate, jobs, WORKERS, chunksize=4)
        return [{**row, "stage": stage} for row in rows]

    rows = evaluate(
        "grid",
        [
            (variant, float(span), float(chord))
            for variant in settings["variant"]
            for span in axis_values(grid["semispan"])
            for chord in axis_values(grid["root_chord"])
        ],
    )
    variants = {v["name"]: v for v in settings["variant"]}
    tops = {}
    for r in passing(rows):
        tops.setdefault(r["variant"], r)
    done = {(r["variant"], r["semispan_m"], r["root_chord_m"]) for r in rows}
    return rows + evaluate(
        "refine",
        [
            (variants[name], span, chord)
            for name, top in list(tops.items())[:2]
            for span in around(top["semispan_m"], grid["semispan"], grid["refine"])
            for chord in around(top["root_chord_m"], grid["root_chord"], grid["refine"])
            if (name, span, chord) not in done
        ],
    )


# -- the finalists -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finalist:
    """A design with its fine analysis and its planar flight in wind."""

    analysis: Analysis
    windy: dict
    line: dict  # its row of candidates.csv


def finalist_designs(problem: Problem, rows: list[dict]) -> dict[str, dict]:
    """Design values of the present fin and of the best passing design of each variant."""
    designs = {"present": problem.present}
    variants = {v["name"]: v for v in problem.settings["variant"]}
    for line in passing(rows):
        name = line["variant"]
        if name not in designs:
            designs[name] = fin_models.fin_values(
                problem.geometry, variants[name], line["semispan_m"], line["root_chord_m"]
            )
    return designs


def _fly_planar(job: tuple) -> dict:
    design, settings, c_mq, calm, duration = job
    return planar(design, settings, c_mq, calm=calm, duration=duration)


def fly_finalists(problem: Problem, designs: dict[str, dict]) -> dict[str, Finalist]:
    """Every design analysed finely and flown in 2D, in wind and in calm air."""
    settings = problem.settings
    built = {name: problem.design(values) for name, values in designs.items()}
    analyses = {
        name: analyse(design, settings, max_step=FINE_STEP) for name, design in built.items()
    }
    jobs = [
        (built[name], settings, found.values["c_mq_rail"], calm, found.apogee_time + 2.0)
        for name, found in analyses.items()
        for calm in (False, True)
    ]
    flights = run_jobs(_fly_planar, jobs, WORKERS)
    result = {}
    for name, windy, calm in zip(designs, flights[::2], flights[1::2], strict=True):
        found = analyses[name]
        line = result_row(name, built[name], problem.model, found, settings)
        line["alpha_max_deg"] = windy["alpha_max_deg"]
        line["failed"] = " ".join(acceptance(line, settings["criterion"]))
        same = fin_models.static_margin_of(built[name], windy["mach"], windy["mass_kg"])
        line.update(
            settle_time_s=windy["settle_time_s"],
            planar_rail_exit_speed_m_s=windy["rail_exit_speed_m_s"],
            planar_margin_rail_cal=windy["margin_rail_cal"],
            planar_margin_error_cal=float(np.max(np.abs(windy["static_margin_cal"] - same))),
            planar_apogee_calm_m=calm["apogee"],
            planar_apogee_wind_m=windy["apogee"],
            weathercock_loss_m=calm["apogee"] - windy["apogee"],
        )
        result[name] = Finalist(found, windy, line)
    return result


def shortlist(problem: Problem, finalists: dict[str, Finalist]) -> dict[str, Finalist]:
    """{"present", "best", "alt1", "alt2"}: the finalists that pass everything, highest planar
    apogee in wind first."""
    good = [n for n, f in finalists.items() if n != "present" and not f.line["failed"]]
    order = sorted(good, key=lambda n: -finalists[n].line["planar_apogee_wind_m"])
    listed = {"present": finalists["present"]}
    listed |= {label: finalists[name] for label, name in zip(LABELS, order, strict=False)}
    listed["present"].line["variant"] = present_variant(problem)
    return listed


def present_variant(problem: Problem) -> str:
    """The variant that has the thickness and the taper of the present fin."""
    fins = problem.geometry["fins"]
    for variant in problem.settings["variant"]:
        if (
            math.isclose(variant["thickness"], fins["thickness"])
            and math.isclose(variant["taper"], fins["tip_chord"] / fins["root_chord"])
            and "sweep_deg" not in variant
        ):
            return variant["name"]
    return "present"


# -- the fin of a CFD file -----------------------------------------------------------------------


def compare_with_cfd(problem: Problem, cfd: CfdFin) -> list[dict]:
    """The fin named in the file: a row with the build-up's values, a row with those of CFD."""
    values = {**problem.present}
    values |= {f"fin_{key}": value for key, value in cfd.dimensions.items()}
    design, settings = problem.design(values), problem.settings
    rows = []
    for label, data in [("build-up", None), ("cfd", cfd)]:
        found = analyse(design, settings, cfd=data, max_step=FINE_STEP)
        duration = found.apogee_time + 2.0
        flight = planar(design, settings, found.values["c_mq_rail"], cfd=data, duration=duration)
        line = result_row(cfd.name, design, problem.model, found, settings)
        line["alpha_max_deg"] = flight["alpha_max_deg"]
        line["planar_apogee_wind_m"] = flight["apogee"]
        line["failed"] = " ".join(acceptance(line, settings["criterion"]))
        rows.append({"values_from": label, **line})
    return rows
