"""The airframe that goes with a motor, from the provisional equations in config/airframe.toml.

Used by the motor sweep. The C'Space rockets keep their explicit geometry files; note that cs2a is
the exception to the rule here (a pro54 motor in an "equal" airframe).
"""

import tomllib
from pathlib import Path

AIRFRAME_FILE = Path(__file__).resolve().parent.parent / "config" / "airframe.toml"


def airframe_type(motor: dict) -> str:
    """"pro54", "pro75" or "pro98", from the motor diameter (m)."""
    return f"pro{round(motor['diameter'] * 1000)}"


def airframe(motor: dict) -> dict:
    """The rocket fields `geometry` and `mass_layout` of the airframe for this motor."""
    with AIRFRAME_FILE.open("rb") as file:
        kind = tomllib.load(file)[airframe_type(motor)]
    return {"geometry": geometry(motor), "mass_layout": kind["mass_layout"]}


def geometry(motor: dict) -> dict:
    """The geometry table (as in config/rockets/) of the airframe for this motor."""
    with AIRFRAME_FILE.open("rb") as file:
        common = tomllib.load(file)
    kind = common[airframe_type(motor)]

    body = common["main_pipe"] + kind["length_offset"] + common["bulkhead"] + motor["case_length"]
    forward, aft = kind["forward_diameter"], kind["aft_diameter"]
    result = {
        "surface_roughness_m": common["surface_roughness_m"],
        "nose": {
            "length": common["nose_length"],
            "base_diameter": forward,
            "shape": common["nose_shape"],
            "shape_parameter": common["nose_shape_parameter"],
        },
    }
    if aft == forward:
        result["forward_tube"] = {"length": body, "diameter": forward}
    else:
        aft_length = body - kind["forward_tube"] - common["transition_length"]
        if aft_length <= 0:
            raise ValueError(f"motor case too short for the {airframe_type(motor)} airframe")
        result["forward_tube"] = {"length": kind["forward_tube"], "diameter": forward}
        result["mid_transition"] = {
            "length": common["transition_length"],
            "fore_diameter": forward,
            "aft_diameter": aft,
        }
        result["aft_tube"] = {"length": aft_length, "diameter": aft}
    result["tail_transition"] = {
        "length": kind["tail_length"],
        "fore_diameter": aft,
        "aft_diameter": kind["tail_diameter"],
    }
    result["fins"] = {
        "count": common["fin_count"],
        "root_chord": common["fin_chord"],
        "tip_chord": common["fin_chord"],
        "semispan": kind["fin_semispan"],
        "sweep_length": kind["fin_sweep"],
        "thickness": common["fin_thickness"],
        "profile": common["fin_profile"],
        # Trailing edge at the end of the motor tube.
        "station": common["nose_length"] + body - common["fin_chord"],
    }
    return result
