"""When the air brake may open, and the state of the rocket at that moment."""

import numpy as np


def state_at(states: dict, i: int) -> tuple[float, float, float]:
    """(height, horizontal speed, speed up) of one stored moment of `flight_states`."""
    return float(states["h"][i]), float(states["vx"][i]), float(states["vz"][i])


def first_allowed(states: dict, burn_time: float, rules: dict) -> int | None:
    """Index of the first state at which the brake may open: after burnout and above
    `min_height` (m above ground, if the rules have one). None if the flight never gets there."""
    allowed = (states["t"] >= burn_time - 1e-6) & (states["h"] >= rules.get("min_height", 0.0))
    return int(np.argmax(allowed)) if allowed.any() else None


def nominal_opening(states: dict, burn_time: float, rules: dict) -> int:
    """`first_allowed` of the nominal flight, which must get there."""
    first = first_allowed(states, burn_time, rules)
    if first is None:
        raise ValueError(f"the nominal flight never reaches the opening height of {rules}")
    return first
