"""Normal-force slope C_N_alpha(M) and centre of pressure x_cp(M) for the 2D model.

Up to Mach 1 this is the library's OpenRocket build-up, unchanged. Above Mach 1 only the fins
differ. The library uses 2/beta per fin area from Mach 1.5 on, with beta = sqrt(M^2 - 1). That is
the pressure coefficient of ONE side of a flat plate; the normal force comes from both sides:

    C_N_alpha = 4/beta * (1 - 1 / (2 beta AR))        linear theory, rectangular fin with its
                                                      tip loss, AR = 2 span / mean chord

With 2/beta the CP of EU1 moves ahead of its CG and the rocket tumbles during the burn. Remove this
file (and use normal_force = "buildup") once the library is corrected, or CFD gives a table.

Between Mach 1 and 1.5 the slope is a straight line, as in the library. The CP of a fin stays
where it is; in reality it moves aft above Mach 1, so the stability here is on the low side.
"""

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.normal_force import normal_force_coefficients

BRIDGE_END = 1.5
MACH = np.unique(np.concatenate([np.linspace(0.0, 1.0, 41), np.linspace(1.0, 3.0, 81)]))


def supersonic_fin_ratio(fins, mach: np.ndarray) -> np.ndarray:
    """Slope with both sides and the tip loss, over the library's 2/beta (Mach >= 1.5)."""
    aspect_ratio = 2.0 * fins.semispan / (0.5 * (fins.root_chord + fins.tip_chord))
    beta = np.sqrt(mach**2 - 1.0)
    if np.any(beta * aspect_ratio < 1.0):
        raise ValueError("the tip loss formula needs beta * AR >= 1: fins too short")
    return 2.0 * (1.0 - 1.0 / (2.0 * beta * aspect_ratio))


def normal_force_table(geometry: dict) -> dict:
    """The library's `rocket.rigid_body.normal_force_table`."""
    vehicle = VehicleGeometry.model_validate(geometry)
    parts = {p.name: p for p in normal_force_coefficients(vehicle, MACH).components}
    fins = parts["fins"].slope.copy()

    fast = MACH >= BRIDGE_END
    fins[fast] *= supersonic_fin_ratio(vehicle.fins, MACH[fast])
    between = (MACH > 1.0) & ~fast
    ends = [fins[MACH == 1.0][0], fins[fast][0]]
    fins[between] = np.interp(MACH[between], [1.0, BRIDGE_END], ends)

    slopes = {name: part.slope for name, part in parts.items()} | {"fins": fins}
    total = sum(slopes.values())
    x_cp = sum(slopes[name] * parts[name].station for name in parts) / total
    return {"mach": MACH.tolist(), "c_n_alpha": total.tolist(), "x_cp": x_cp.tolist()}
