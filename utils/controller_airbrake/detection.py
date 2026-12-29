"""Detection of lift-off and of the end of the burn (report 9.1.7), from the accelerometer and the
filter's speed. Used as `detector` of the control loop: called at every accelerometer reading.

    lift-off             axial acceleration and speed above their thresholds; it starts the timer
    burnout, main        timer at `timer_margin` x the nominal burn time
    burnout, secondary   axial acceleration below a threshold for `burnout_hold` seconds

An accelerometer does not measure gravity: at rest on the rail it reads +g sin(elevation). With
`remove_gravity` that part is taken off first, so "acceleration" is the change of the speed along the
rail. Without it the reading is used as it is.
"""

import math

from rocket_physics.constants import STANDARD_GRAVITY_M_S2


class Detector:
    def __init__(
        self,
        burn_time: float,
        rail_elevation: float,
        *,
        remove_gravity: bool,
        liftoff_acceleration: float,
        liftoff_speed: float,
        timer_margin: float,
        burnout_acceleration: float,
        burnout_hold: float,
    ):
        """burn_time: nominal (s); rail_elevation: deg; thresholds in m/s^2, m/s and s."""
        self.burn_time, self.timer_margin = burn_time, timer_margin
        self.liftoff_acceleration, self.liftoff_speed = liftoff_acceleration, liftoff_speed
        self.burnout_acceleration, self.burnout_hold = burnout_acceleration, burnout_hold
        sine = math.sin(math.radians(rail_elevation))
        self.offset = STANDARD_GRAVITY_M_S2 * sine if remove_gravity else 0.0
        self.liftoff = None  # s, when it was detected
        self.burnout = None  # s, by the acceleration
        self.below_since = None

    @property
    def timer(self) -> float | None:
        """When the timer says that the motor is empty."""
        if self.liftoff is None:
            return None
        return self.liftoff + self.timer_margin * self.burn_time

    def __call__(self, t: float, reading: float, estimate) -> None:
        acceleration = reading - self.offset
        if self.liftoff is None:
            if acceleration > self.liftoff_acceleration and estimate.speed > self.liftoff_speed:
                self.liftoff = t
        elif self.burnout is None:
            if acceleration >= self.burnout_acceleration:
                self.below_since = None
            elif self.below_since is None:
                self.below_since = t
            elif t - self.below_since >= self.burnout_hold - 1e-9:
                self.burnout = t
