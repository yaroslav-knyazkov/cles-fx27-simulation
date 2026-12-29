"""Controller A of the report: the laws C1, C2 and C3 and the loop around them (Algorithm 4).

A controller is a plain callable `estimate -> extension` (0 closed, 1 open), so it can be given as
`controller=` to the library's flight. It predicts with `Coast` from NOMINAL data only. The
estimate has no horizontal speed: it is read from the nominal flight as a function of height.

Each call does Algorithm 4:
  1. invalid estimate: go to the fail-safe opening;
  2. below the minimum opening height: stay closed;
  3. propagate the state over the delay, the petals following the opening applied now
     (`delay_compensation` in config/controllers/ turns this off);
  4. the law gives the opening, which the flight applies one delay later.
Before the earliest opening time the flight does not call it, and at the apogee the flight closes
the brake (both in the library's control loop).

A controller remembers its petals: use a new one, or `reset()`, for every flight.
"""

import math

import numpy as np

from utils.controller_airbrake.sensing import ValidState
from utils.flight.coast import Coast, Table

PETAL_ANGLE = 54.0  # deg, petal rotation from closed to fully open (report, table of the design)


class ApogeeController:
    """Everything but the law itself (`law`)."""

    def __init__(
        self,
        coast: Coast,
        target: float,
        vx_of_height,
        *,
        rate_hz: float,
        latency: float,
        start_state: tuple[float, float, float],
        min_height: float = 0.0,
        body=None,
        compensate: bool = True,
        valid: ValidState = ValidState(),
        fail_safe: float = 1.0,
    ):
        """vx_of_height  horizontal speed to predict with, a function of height (m/s)
        latency       s from the estimate to the moment the answer is applied
        start_state   nominal (h, vx, vz) at the earliest opening moment
        body          c(M) of the prediction plant (None: the nominal table)
        compensate    False: leave out step 3, as if there were no delay
        valid         when an estimate counts as valid
        fail_safe     opening while it does not
        """
        if not 0.0 <= latency <= 1.0 / rate_hz + 1e-9:
            raise ValueError(f"latency {latency} s must be between 0 and one period (1/rate_hz)")
        self.coast, self.target, self.vx_of_height = coast, target, vx_of_height
        self.period, self.latency = 1.0 / rate_hz, latency
        self.start_state, self.min_height, self.body = start_state, min_height, body
        self.compensate, self.valid = compensate, valid
        self.fail_safe = fail_safe
        self.reset()

    def reset(self) -> None:
        """A new flight: petals closed, no command yet."""
        self.time = None  # of the last call
        self.extension = 0.0  # where the petals are at that time
        self.command = 0.0  # the last answer
        self.previous = 0.0  # the answer before it
        self.invalid_calls = 0
        self.log = []  # (t, h, vx, vz, extension, command) of the state the law saw

    def predict(self, h, vx, vz, extension, command) -> float:
        """Apogee if the petals move from `extension` to `command` and stay there."""
        return self.coast.apogee(
            h, vx, vz, extension=extension, command=command, body=self.body
        )

    def law(self, h: float, vx: float, vz: float, extension: float) -> float:
        raise NotImplementedError

    def saturate(self, extension: float) -> float:
        return min(max(extension, 0.0), self.coast.max_extension)

    def _move(self, extension: float, command: float, duration: float) -> float:
        reach = self.coast.max_rate * duration
        return extension + min(max(command - extension, -reach), reach)

    def _update_petals(self, t: float) -> None:
        """Where the petals are at `t`: the answer of the last call arrived `latency` after it."""
        if self.time is not None:
            elapsed = t - self.time
            waiting = min(self.latency, elapsed)
            self.extension = self._move(self.extension, self.previous, waiting)
            self.extension = self._move(self.extension, self.command, elapsed - waiting)
        self.time = t

    def __call__(self, estimate) -> float:
        self._update_petals(estimate.time)
        h, vz = estimate.height, estimate.speed
        applied = self.command  # the last answer is (or becomes) active during the delay
        if not self.valid.holds(estimate):
            self.invalid_calls += 1
            answer = self.saturate(self.fail_safe)
        elif h < self.min_height:
            answer = 0.0
        else:
            vx = self.vx_of_height(h)
            self.extension = min(self.extension, self.coast.largest_opening(h, vx, vz))
            extension = self.extension
            if self.latency > 0.0 and self.compensate:
                h, vx, vz = self.coast.advance(
                    self.latency, h, vx, vz, extension=extension, command=applied
                )
                extension = self._move(extension, applied, self.latency)
                extension = min(extension, self.coast.largest_opening(h, vx, vz))
            answer = self.law(h, vx, vz, extension)
            answer = float(self.saturate(answer))
            self.log.append((estimate.time, h, vx, vz, extension, answer))
        self.previous, self.command = applied, answer
        return answer


class BoundedTrajectory(ApogeeController):
    """C1: compare the speed with two trajectories that end at the target, brake closed (vz0)
    and fully open (vz1), both computed before the flight."""

    TABLE_STEP = 5.0  # m

    def __init__(self, coast, target, vx_of_height, **options):
        super().__init__(coast, target, vx_of_height, **options)
        self.heights = np.arange(0.0, target, self.TABLE_STEP)
        self.tables = [
            Table(*self._backwards(opening), self.TABLE_STEP) for opening in (0.0, 1.0)
        ]

    def _backwards(self, opening: float):
        """(height, speed up) of the trajectory that ends at the target.

        Integrated downwards from the apogee for z = vz^2, which stays smooth at vz = 0:
            dz/dh = -2 (g + (D/m) vz / V)
        """
        coast, body = self.coast, self.body or self.coast.body

        def slope(h, z):
            vx, vz = self.vx_of_height(h), math.sqrt(max(z, 0.0))
            speed = math.hypot(vx, vz)
            mach = speed / coast.sound(h)
            allowed = min(opening, coast.largest_opening(h, vx, vz))
            cd = body(mach) + allowed * coast.brake_cd(mach)
            drag_per_mass = 0.5 * coast.density(h) * coast.area * cd / coast.mass
            return -2.0 * (coast.g + drag_per_mass * speed * vz)

        heights, speeds = [self.target], [0.0]
        h, z = self.target, 0.0
        for lower in self.heights[::-1]:
            dh = lower - h  # negative
            k1 = slope(h, z)
            k2 = slope(h + dh / 2, z + dh / 2 * k1)
            k3 = slope(h + dh / 2, z + dh / 2 * k2)
            k4 = slope(lower, z + dh * k3)
            z += dh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            h = lower
            heights.append(h)
            speeds.append(math.sqrt(z))
        return heights[::-1], speeds[::-1]

    def bounds(self, height: float) -> tuple[float, float]:
        """(vz0, vz1) at a height; both 0 at and above the target."""
        if height >= self.target:
            return 0.0, 0.0
        return self.tables[0](height), self.tables[1](height)

    def law(self, h, vx, vz, extension):
        slow, fast = self.bounds(h)
        if fast - slow < 1e-9:
            return 1.0 if vz >= fast else 0.0
        return self.saturate((vz - slow) / (fast - slow))


class ProportionalDerivative(ApogeeController):
    """C2: delta = 1 - Kp e - Kd de/dt, with e = target - apogee with fully open petals.

    The gains can be given as numbers (k_p in 1/m, k_d in s/m) or relative to the authority A0,
    the apogee the brake can take away at the earliest opening moment, so that one setting suits
    any rocket: k_p = k_p_factor / A0 (factor 1: the report's eq.), k_d = k_d_factor / A0.

    With the report's gain the apogee ends about e0 / e = 37 % of the first error too LOW: the
    gain assumes the authority stays A0, but it falls to zero at the apogee. With no model error
    and no saturation, de/dA = k_p e, so the final error is e0 exp(-k_p A0).
    """

    def __init__(
        self, coast, target, vx_of_height, k_p=None, k_d=None, k_p_factor=1.0, k_d_factor=0.0,
        **options,
    ):
        super().__init__(coast, target, vx_of_height, **options)
        state = self.start_state
        self.authority = self.predict(*state, 0.0, 0.0) - self.predict(*state, 0.0, 1.0)
        self.k_p = k_p_factor / self.authority if k_p is None else k_p
        self.k_d = k_d_factor / self.authority if k_d is None else k_d

    def reset(self):
        super().reset()
        self.error = None

    def law(self, h, vx, vz, extension):
        error = self.target - self.predict(h, vx, vz, extension, 1.0)
        rate = 0.0 if self.error is None else (error - self.error) / self.period
        self.error = error
        return self.saturate(1.0 - self.k_p * error - self.k_d * rate)


class Bisection(ApogeeController):
    """C3: the opening whose predicted apogee is the target (Algorithm 3)."""

    def __init__(self, coast, target, vx_of_height, bisections: int = 7, **options):
        super().__init__(coast, target, vx_of_height, **options)
        self.bisections = bisections

    def law(self, h, vx, vz, extension):
        if self.predict(h, vx, vz, extension, 0.0) <= self.target:
            return 0.0
        if self.predict(h, vx, vz, extension, self.coast.max_extension) >= self.target:
            return self.coast.max_extension
        low, high = 0.0, self.coast.max_extension
        for _ in range(self.bisections):
            middle = 0.5 * (low + high)
            if self.predict(h, vx, vz, extension, middle) > self.target:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)


LAWS = {"C1": BoundedTrajectory, "C2": ProportionalDerivative, "C3": Bisection}
