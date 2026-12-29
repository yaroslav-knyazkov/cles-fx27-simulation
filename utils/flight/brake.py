"""The petals: their drag coefficient over Mach, the limit of their opening, and their movement.

Limit of the opening (report 9.1.9). The petals are designed for a dynamic pressure q_limit fully
open. If their area grows in proportion to the opening delta, the force on a petal stays below its
design value as long as
    delta <= delta_max(q) = min(1, q_limit / q).

c_b(M) of a blunt body, Niskanen (2009), eq. B.1, B.2 (stagnation pressure) and 3.94 (base drag):
    M < 1   0.85 (1 + M^2/4 + M^4/40) + 0.12 + 0.13 M^2
    M > 1   0.85 (1.84 - 0.76/M^2 + 0.166/M^4 + 0.035/M^6) + 0.25/M
"""

import math

import numpy as np

PETALS_PER_SET = 3
PETAL_AREA = 971.29e-6  # m^2, exposed area of one fully open petal (report, table 4)

# Mach numbers of the c_b(M) table; the two formulas do not quite meet at Mach 1.
MACH = np.concatenate([np.linspace(0.0, 0.99, 100), np.linspace(1.0, 5.0, 401)])


def blunt_body_cb(mach: np.ndarray) -> np.ndarray:
    """Drag coefficient of a flat plate across the flow, on its own area."""
    m = np.asarray(mach, dtype=float)
    slow = 0.85 * (1.0 + m**2 / 4 + m**4 / 40) + 0.12 + 0.13 * m**2
    f = np.maximum(m, 1.0)
    fast = 0.85 * (1.84 - 0.76 / f**2 + 0.166 / f**4 + 0.035 / f**6) + 0.25 / f
    return np.where(m < 1.0, slow, fast)


def largest_opening(q: float, q_limit: float) -> float:
    """delta_max at the dynamic pressure q (Pa)."""
    return 1.0 if q <= q_limit else q_limit / q


class Petals:
    """The opening over time: it moves to the last command at `max_rate`, and never past the
    opening allowed at the present dynamic pressure."""

    def __init__(self, max_rate: float, max_extension: float, q_limit: float = math.inf):
        self.max_rate, self.max_extension, self.q_limit = max_rate, max_extension, q_limit
        self.time, self.start, self.target = 0.0, 0.0, 0.0
        self.blocked = None  # an opening the petals are stuck at

    def command(self, t: float, value: float, q: float) -> None:
        """A new command: the movement starts from where the petals really are."""
        self.start = self.position(t, q)
        self.time = t
        self.target = min(max(value, 0.0), self.max_extension)

    def position(self, t: float, q: float) -> float:
        if self.blocked is not None:
            return self.blocked
        reach = self.max_rate * (t - self.time)
        opening = self.start + min(max(self.target - self.start, -reach), reach)
        if q > self.q_limit:
            return min(opening, self.q_limit / q)
        return opening
