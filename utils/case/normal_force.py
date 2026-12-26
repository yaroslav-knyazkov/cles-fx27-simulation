"""Normal-force slope C_N_alpha(M) and centre of pressure x_cp(M): the 2D model and fin sizing.

Up to Mach 1 this is the library's OpenRocket build-up, unchanged. Above Mach 1 only the fins
differ. The library uses 2/beta per fin area from Mach 1.5 on, with beta = sqrt(M^2 - 1). That is
the pressure coefficient of ONE side of a flat plate; the normal force comes from both sides:

    C_N_alpha = 4/beta * (1 - 1 / (2 beta AR))        linear theory, rectangular fin with its
                                                      tip loss, AR = 2 span / mean chord

This holds for beta AR >= 1. Shorter fins get AR (pi/2 + (2 - pi/2) beta AR), a straight line from
slender-wing theory (pi/2 AR) to the formula above at beta AR = 1: OUR APPROXIMATION, needed only
for the shortest fins of the fin sizing grid.

With 2/beta the CP of EU1 moves ahead of its CG and the rocket tumbles during the burn. Remove this
file (and use normal_force = "buildup") once the library is corrected, or CFD gives a table.

Between Mach 1 and 1.5 the slope is a straight line, as in the library. The CP of a fin stays
where it is; in reality it moves aft above Mach 1, so the stability here is on the low side.
"""

import math

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients

BRIDGE = np.array([1.0, 1.5])  # Mach numbers of the straight line
MACH = np.unique(np.concatenate([np.linspace(0.0, 1.0, 41), np.linspace(1.0, 3.0, 81)]))


def supersonic_fin_ratio(fins, mach: np.ndarray) -> np.ndarray:
    """Slope with both sides and the tip loss, over the library's 2/beta (Mach >= 1.5)."""
    aspect_ratio = 2.0 * fins.semispan / (0.5 * (fins.root_chord + fins.tip_chord))
    slender = np.sqrt(mach**2 - 1.0) * aspect_ratio  # beta AR
    short = slender / 2.0 * (math.pi / 2 + (2.0 - math.pi / 2) * slender)
    return np.where(slender >= 1.0, 2.0 * (1.0 - 1.0 / (2.0 * np.maximum(slender, 1.0))), short)


def _library_lift(vehicle: VehicleGeometry, mach: np.ndarray):
    parts = normal_force_coefficients(vehicle, mach).components
    slope, station = np.array([p.slope for p in parts]), np.array([p.station for p in parts])
    return slope, station, [p.name for p in parts].index("fins")


def part_lift(vehicle: VehicleGeometry, mach) -> tuple[np.ndarray, np.ndarray]:
    """(slope per rad, station m) of each lifting part, shape (parts, mach)."""
    mach = np.atleast_1d(np.asarray(mach, dtype=float))
    slope, station, fins = _library_lift(vehicle, mach)
    fast = mach >= BRIDGE[1]
    slope[fins, fast] *= supersonic_fin_ratio(vehicle.fins, mach[fast])
    between = (mach > BRIDGE[0]) & ~fast
    if between.any():
        ends = _library_lift(vehicle, BRIDGE)[0][fins]
        ends[1] *= supersonic_fin_ratio(vehicle.fins, BRIDGE[1:])[0]
        slope[fins, between] = np.interp(mach[between], BRIDGE, ends)
    return slope, station


def total_lift(slope: np.ndarray, station: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(C_N_alpha, x_cp) of the whole rocket."""
    total = slope.sum(axis=0)
    return total, (slope * station).sum(axis=0) / total


def normal_force_table(geometry: dict) -> dict:
    """The library's `rocket.rigid_body.normal_force_table`."""
    c_n_alpha, x_cp = total_lift(*part_lift(VehicleGeometry.model_validate(geometry), MACH))
    return {"mach": MACH.tolist(), "c_n_alpha": c_n_alpha.tolist(), "x_cp": x_cp.tolist()}
