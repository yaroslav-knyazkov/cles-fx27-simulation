"""Tasks 5.3 and 5.4: the variants that are flown, and their table."""

import tomllib

from utils.paths import CONFIG
from utils.report import flights as fl
from utils.report import variants as vary

CASES = ["cs1", "eu1"]
LAW = "C3"
LATER = 5.0  # s after burnout


# What the controller does, for one lost sensor and for both.
ONE_LOST = {
    "goes on": {},
    "opens fully": {"valid": {"sensors_needed": 2}, "fail_safe": 1.0},
}
BOTH_LOST = {"opens fully": {"fail_safe": 1.0}, "closes": {"fail_safe": 0.0}}


def _losses() -> dict[str, dict]:
    result = {}
    for sensors, answers in [
        (["barometer"], ONE_LOST), (["accelerometer"], ONE_LOST),
        (["barometer", "accelerometer"], BOTH_LOST),
    ]:  # fmt: skip
        name = sensors[0] if len(sensors) == 1 else "both sensors"
        for text, after in [("at burnout", 0.0), (f"{LATER:.0f} s later", LATER)]:
            for answer, changes in answers.items():
                lost = {sensor: after for sensor in sensors}
                result[f"{name} lost {text}, {answer}"] = {"lost": lost} | changes
    return result


FAULTS = {
    "none": {},
    **_losses(),
    "petals blocked at 0": {"blocked": 0.0},
    "petals blocked at 0.5": {"blocked": 0.5},
    "petals blocked at 1": {"blocked": 1.0},
    "burnout by the timer only": {"start": "timer"},
    "burnout by the acceleration only": {"start": "acceleration"},
}


def gusts() -> dict[str, dict]:
    with (CONFIG / "weather" / "gusts.toml").open("rb") as file:
        sigma = tomllib.load(file)
    return {"none": {}} | {
        f"{name} ({sigma[f'{name}_m_s']:.2f} m/s)": {"gust_m_s": sigma[f"{name}_m_s"]}
        for name in ["light", "moderate"]
    }


def study(case: str, airbrake: str, plan: dict[str, dict], samples: int, workers: int):
    """One row per variant of `plan` (the first one must be the plain flight)."""
    arguments = fl.arguments(case, airbrake, fl.SELECTED)
    flown = vary.fly_variants(arguments, LAW, list(plan.values()), samples, workers)
    helped = vary.reachable(flown)
    rows = []
    for k, name in enumerate(plan):
        error = vary.column(flown, k, "error_m")
        some = {f"reachable_{key}": value for key, value in fl.errors(error[helped]).items()}
        rows.append(
            {"case": case, "airbrake": airbrake, "variant": name, "flights": error.size}
            | fl.errors(error)
            | {"reachable_flights": int(helped.sum())}
            | some
        )
    return rows
