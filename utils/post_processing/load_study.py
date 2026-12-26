"""All load cases of one flight, solved: every moment of it, the parachute openings, and the
hand-typed case of the MATLAB script. Used by runs/post_processing/loads.py."""

from dataclasses import dataclass

import numpy as np

from utils.post_processing import load_sweep

COMPARISON = "hand-typed case (not a bound)"


@dataclass(frozen=True)
class LoadStudy:
    in_flight: list  # the cases of the flight, one per moment
    parachute: list  # the cases of the parachute openings
    flight: load_sweep.Swept  # N, V, M of the cases above
    openings: load_sweep.Swept
    design: load_sweep.Swept  # flight and parachutes: what the structure is designed for
    typed: load_sweep.Swept
    worst: list[dict]  # the worst case of every joint and load, per set of cases
    top_speed: float  # m/s, of the hand-typed case
    peak_thrust: float  # N, of the hand-typed case
    site: float  # m above sea level


def solve(structure, result, history, flight, design_angle: float) -> LoadStudy:
    in_flight = load_sweep.flight_cases(flight)
    parachute = load_sweep.parachute_cases(structure, result, history)
    # The flight's own top speed and peak thrust, taken together with a design angle.
    top_speed = max(s.air_speed for s in flight.states)
    peak_thrust = max(s.thrust for s in flight.states)
    site = float(flight.states[0].altitude)
    state = (structure, top_speed, design_angle, peak_thrust, site)
    typed = load_sweep.normal_envelope(*state)
    if any(s.brake_opening > 0 for s in flight.states):
        typed += load_sweep.brake_envelope(*state)

    swept = load_sweep.sweep(structure, flight.states)
    openings = load_sweep.sweep(structure, parachute)
    typed_swept = load_sweep.sweep(structure, typed)
    design = load_sweep.join(swept, openings)
    design_times = list(flight.t) + [np.nan] * len(parachute)
    worst = [
        row
        for source, cases, times, loads in [
            ("flight", in_flight, flight.t, swept),
            ("parachute", parachute, None, openings),
            ("design", in_flight + parachute, design_times, design),
            (COMPARISON, typed, None, typed_swept),
        ]
        for row in load_sweep.worst_rows(structure, source, cases, times, loads)
    ]
    return LoadStudy(
        in_flight,
        parachute,
        swept,
        openings,
        design,
        typed_swept,
        worst,
        top_speed,
        peak_thrust,
        site,
    )
