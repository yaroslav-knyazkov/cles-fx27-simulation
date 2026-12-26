"""Mechanics of the internal loads: one planar rigid body, and the loads through cuts along it.

Ported from rocket_loads_2.m (solveCase, internalLoads, screwLoads, the screening stress), with its
signs: x from the nose tip towards the tail; Fx positive towards the tail; Fy transverse; N positive
in tension; V the sum of the transverse forces above the cut; M the bending moment of that sum.

Nothing here knows about aerodynamics: it takes point masses and point loads. Limits: planar and
quasi-static (no vibration, no snatch dynamics); axial forces have no lever arm (a couple must be
given as a pair of transverse forces); the masses are points, so give distributed mass as slices.
SI units.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointLoads:
    """Forces (N) at axial positions x (m from the nose tip)."""

    x: np.ndarray
    fx: np.ndarray
    fy: np.ndarray


def point_loads(x, fx=0.0, fy=0.0) -> PointLoads:
    """Point loads; a scalar fx or fy is used at every x."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return PointLoads(x, fx + np.zeros(x.shape), fy + np.zeros(x.shape))


def combine(*loads: PointLoads) -> PointLoads:
    """All the loads together."""
    empty = point_loads([])
    every = (empty, *loads)
    joined = {key: np.concatenate([getattr(a, key) for a in every]) for key in ("x", "fx", "fy")}
    return PointLoads(**joined)


@dataclass(frozen=True)
class Support:
    """"free": flight, inertia balances everything. "axial": standing on a support at x.
    "two": lying on two supports at x."""

    kind: str
    x: tuple[float, ...] = ()


FREE = Support("free")


@dataclass(frozen=True)
class Solution:
    """Every force on the body in equilibrium: weights, applied loads, reactions and, in flight,
    inertial loads."""

    x: np.ndarray  # m
    fx: np.ndarray  # N
    fy: np.ndarray  # N
    reaction: PointLoads
    weight: float  # N
    xcg: float  # m
    acceleration_up: float  # m/s^2 along the axis towards the nose, NaN unless free


def solve_case(xm, wm, g: float, gdir, external: PointLoads, support: Support) -> Solution:
    """Equilibrium of point masses of weight wm (N) at xm (m) under the external loads.

    gdir is the gravity direction in the body frame, (axial, transverse). A free body gets the
    d'Alembert loads of its translation and pitch acceleration (inertia relief); it needs mass
    at two places at least."""
    xm, wm = np.asarray(xm, dtype=float), np.asarray(wm, dtype=float)
    mass = wm / g
    total = mass.sum()
    xcg = float(mass @ xm / total)

    x = np.concatenate([xm, external.x])
    fx = np.concatenate([wm * gdir[0], external.fx])
    fy = np.concatenate([wm * gdir[1], external.fy])

    reaction = point_loads([])
    inertial = point_loads([])
    acceleration_up = np.nan
    if support.kind == "axial":
        reaction = point_loads(support.x[0], fx=-fx.sum())
    elif support.kind == "two":
        x1, x2 = support.x
        if x1 == x2:
            raise ValueError("the two supports must be at different positions")
        second = -((x - x1) @ fy) / (x2 - x1)  # moment balance about the first support
        first = -fy.sum() - second
        axial = np.array([-fx.sum(), 0.0])
        reaction = point_loads([x1, x2], fx=axial, fy=np.array([first, second]))
    elif support.kind == "free":
        ax = fx.sum() / total
        ay = fy.sum() / total
        pitch = (x - xcg) @ fy / (mass @ (xm - xcg) ** 2)
        inertial = point_loads(xm, fx=-mass * ax, fy=-mass * (ay + pitch * (xm - xcg)))
        acceleration_up = -ax
    else:
        raise ValueError(f"unknown support '{support.kind}'; known: free, axial, two")

    every = combine(PointLoads(x, fx, fy), reaction, inertial)
    return Solution(every.x, every.fx, every.fy, reaction, float(wm.sum()), xcg, acceleration_up)


def internal_loads(solution: Solution, cuts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N (N), V (N) and M (N m) through cuts at the positions `cuts` (m): everything above the
    cut (smaller x) is summed. A load exactly on a cut counts as below it."""
    cuts = np.atleast_1d(np.asarray(cuts, dtype=float))
    above = (solution.x[:, None] < cuts).astype(float)
    n = -(solution.fx @ above)
    v = solution.fy @ above
    m = cuts * v - (solution.fy * solution.x) @ above
    return n, v, m


def closure(solution: Solution) -> np.ndarray:
    """N, V, M past the last load: about zero for a body in equilibrium."""
    beyond = solution.x.max() + 1.0
    return np.array(internal_loads(solution, beyond))[:, 0]


def screw_loads(n, v, m, count, radius):
    """(axial, across, resultant) load (N) on the most loaded screw of a joint with `count`
    screws on a circle of `radius` (m). NaN below 3 screws (a latch).

    The screws carry the whole axial load, in compression too (no bearing contact)."""
    count = np.where(np.asarray(count) < 3, np.nan, count)
    axial = (np.abs(n) + 2 * np.abs(m) / radius) / count
    across = np.abs(v) / count
    return axial, across, np.hypot(axial, across)


def section_stress(n, m, diameter: float, wall: float):
    """Screening stress (Pa) of a thin tube: |N|/A + |M| (D/2) / I. No shear, no hole stress
    concentration, no buckling."""
    inner = diameter - 2 * wall
    area = np.pi / 4 * (diameter**2 - inner**2)
    inertia = np.pi / 64 * (diameter**4 - inner**4)
    return np.abs(n) / area + np.abs(m) * (diameter / 2) / inertia
