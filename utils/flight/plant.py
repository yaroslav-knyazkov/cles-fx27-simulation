"""Plant A as a fast point mass: the library's flight from ignition to the apogee, in plain floats.

The library's flight takes 4 to 12 s with sensors, too long for the thousands of controlled flights
of the report. This one integrates the same equations on the same time grid with the same scheme
(RK4), and takes a few hundredths of a second. tests/flight/test_plant.py flies both and compares
them. It only flies the point mass, up to the apogee, with a constant or a height-dependent wind.

Beyond the library's flight it can have: petals with a limited opening (utils/flight/brake.py),
petals that are stuck, and a wind given as a function of time and height.

State: h height above ground (m), vn, ve velocity North and East, vz speed up (m/s), m mass (kg).
"""

import math
from bisect import bisect_right

import numpy as np
from rocket_physics.numerics.grid import make_step_grid

from utils.flight.brake import Petals
from utils.flight.coast import Coast, wind_of

COLUMNS = ["t", "h", "vn", "ve", "vz", "q", "extension", "command"]
AT_REST = 1e-9  # m/s, below this the speed through the air has no direction


class Plant:
    """One rocket in one weather (a scenario of the point mass)."""

    def __init__(self, scenario: dict, wind=None):
        """wind: function (t, h) -> (North, East) velocity of the air; None: the scenario's."""
        self.scenario = scenario
        self.coast = Coast(scenario)  # same tables of c(M), atmosphere and brake
        motor, site = scenario["motor"], scenario["site"]
        self.burn_time = motor["burn_time"]
        self.flow = motor["propellant_mass"] / self.burn_time
        self.propellant = motor["propellant_mass"]
        self.curve_t, self.curve_f = motor["thrust_curve"]["t"], motor["thrust_curve"]["F"]
        self.rail_length = site["rail_length"]
        elevation, azimuth = (math.radians(site[k]) for k in ["rail_elevation", "rail_azimuth"])
        self.rail = (
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        )
        if wind is None:
            constant = wind_of(scenario)
            wind = lambda t, h: constant  # noqa: E731
        self.wind = wind

    # -- the forces ----------------------------------------------------------------------------

    def thrust(self, t: float) -> float:
        times = self.curve_t
        i = bisect_right(times, t)
        if i == 0:
            return self.curve_f[0]
        if i == len(times):
            return self.curve_f[-1]
        t0, f0 = times[i - 1], self.curve_f[i - 1]
        return f0 + (t - t0) / (times[i] - t0) * (self.curve_f[i] - f0)

    def forces(self, t, h, vn, ve, vz, m, burning, petals):
        """(acceleration North, East, up without gravity; their part along the rocket axis;
        dynamic pressure). The rocket points into the relative wind."""
        coast = self.coast
        wind_n, wind_e = self.wind(t, h)
        un, ue = vn - wind_n, ve - wind_e
        speed = math.sqrt(un * un + ue * ue + vz * vz)
        q = 0.5 * coast.density(h) * speed * speed
        mach = speed / coast.sound(h)
        cd = coast.body(mach)
        opening = petals.position(t, q) if petals is not None else 0.0
        if opening:
            cd += opening * coast.brake_cd(mach)
        along = ((self.thrust(t) if burning else 0.0) - q * coast.area * cd) / m
        if speed < AT_REST:
            axis = self.rail
        else:
            axis = (un / speed, ue / speed, vz / speed)
        return along * axis[0], along * axis[1], along * axis[2], along, q

    def _free_step(self, t, dt, state, burning, petals):
        """RK4 over dt; (new state, axial specific force and dynamic pressure at the start)."""
        h, vn, ve, vz, m = state
        g, flow = self.coast.g, self.flow if burning else 0.0
        half, sixth = 0.5 * dt, dt / 6.0
        an1, ae1, au1, axial, q = self.forces(t, h, vn, ve, vz, m, burning, petals)
        au1 -= g
        w2 = vz + half * au1
        an2, ae2, au2, _, _ = self.forces(
            t + half, h + half * vz, vn + half * an1, ve + half * ae1, w2, m - half * flow,
            burning, petals,
        )  # fmt: skip
        au2 -= g
        w3 = vz + half * au2
        an3, ae3, au3, _, _ = self.forces(
            t + half, h + half * w2, vn + half * an2, ve + half * ae2, w3, m - half * flow,
            burning, petals,
        )  # fmt: skip
        au3 -= g
        w4 = vz + dt * au3
        an4, ae4, au4, _, _ = self.forces(
            t + dt, h + dt * w3, vn + dt * an3, ve + dt * ae3, w4, m - dt * flow, burning, petals
        )
        au4 -= g
        new = (
            h + sixth * (vz + 2.0 * (w2 + w3) + w4),
            vn + sixth * (an1 + 2.0 * (an2 + an3) + an4),
            ve + sixth * (ae1 + 2.0 * (ae2 + ae3) + ae4),
            vz + sixth * (au1 + 2.0 * (au2 + au3) + au4),
            m - dt * flow,
        )
        return new, axial, q

    # -- the rail ------------------------------------------------------------------------------

    def _rail_acceleration(self, t, s, speed, m, burning) -> float:
        """Along the rail; 0 while the thrust does not lift the rocket."""
        e = self.rail
        h = s * e[2]
        wind_n, wind_e = self.wind(t, h)
        un, ue, uz = speed * e[0] - wind_n, speed * e[1] - wind_e, speed * e[2]
        air = math.sqrt(un * un + ue * ue + uz * uz)
        cd = self.coast.body(air / self.coast.sound(h))
        drag = 0.5 * self.coast.density(h) * air * self.coast.area * cd  # over the speed
        thrust = self.thrust(t) if burning else 0.0
        along = thrust - drag * (un * e[0] + ue * e[1] + uz * e[2])
        a = along / m - self.coast.g * e[2]
        return 0.0 if (speed <= 0.0 and s <= 0.0 and a <= 0.0) else a

    def _rail_step(self, t, dt, s, speed, m, burning):
        flow = self.flow if burning else 0.0
        half = 0.5 * dt
        a1 = self._rail_acceleration(t, s, speed, m, burning)
        v2 = speed + half * a1
        a2 = self._rail_acceleration(t + half, s + half * speed, v2, m - half * flow, burning)
        v3 = speed + half * a2
        a3 = self._rail_acceleration(t + half, s + half * v2, v3, m - half * flow, burning)
        v4 = speed + dt * a3
        a4 = self._rail_acceleration(t + dt, s + dt * v3, v4, m - dt * flow, burning)
        s_new = s + dt / 6.0 * (speed + 2.0 * (v2 + v3) + v4)
        v_new = speed + dt / 6.0 * (a1 + 2.0 * (a2 + a3) + a4)
        if s_new < 0.0:
            s_new = v_new = 0.0
        return s_new, v_new, m - dt * flow

    def _leave_rail(self, t, dt, s, speed, m, burning) -> tuple[float, float, float]:
        """(time after t, speed, mass) at which the travel reaches the rail length."""
        low, high = 0.0, dt
        for _ in range(45):
            middle = 0.5 * (low + high)
            if self._rail_step(t, middle, s, speed, m, burning)[0] >= self.rail_length:
                high = middle
            else:
                low = middle
        _, speed, m = self._rail_step(t, high, s, speed, m, burning)
        return high, speed, m

    # -- the flight ----------------------------------------------------------------------------

    def fly(self, loop=None, max_step: float = 0.05, duration: float = 160.0) -> dict:
        """From ignition to the apogee.

        loop   the sensors, filter and controller (utils/controller_airbrake/loop.py) or None.
               `times(duration)` are the moments it must be asked at, `before_step(t, ...)` is
               called at the start of every step, and `petals` is its brake.
        Returns {apogee, apogee_time, rail_exit_speed} and one list per name in COLUMNS.
        """
        petals: Petals | None = None if loop is None else loop.petals
        points = [self.burn_time, *(loop.times(duration) if loop is not None else [])]
        grid = make_step_grid(0.0, duration, max_step=max_step, extra_points=points).tolist()
        rows = []
        e = self.rail
        s = speed = 0.0
        mass = float(self.scenario["rocket"]["dry_mass"]) + self.propellant
        on_rail, exit_speed = True, math.nan
        state = (0.0, 0.0, 0.0, 0.0, mass)
        burnout = self.burn_time - 1e-9

        for t, t_next in zip(grid[:-1], grid[1:], strict=True):
            burning, dt = t < burnout, t_next - t
            if on_rail:
                acceleration = self._rail_acceleration(t, s, speed, mass, burning)
                axial = acceleration + self.coast.g * e[2]
                density = self.coast.density(state[0])
                q = 0.5 * density * speed * speed
            else:
                _, _, _, axial, q = self.forces(t, *state, burning, petals)
            if loop is not None:
                loop.before_step(t, state[0], state[3], axial, q)
            opening = petals.position(t, q) if petals is not None else 0.0
            rows.append((t, *state[:4], q, opening, loop.command if loop is not None else 0.0))

            if on_rail:
                s_new, speed_new, mass_new = self._rail_step(t, dt, s, speed, mass, burning)
                if s_new < self.rail_length:
                    s, speed, mass = s_new, speed_new, mass_new
                    state = (s * e[2], speed * e[0], speed * e[1], speed * e[2], mass)
                    continue
                used, exit_speed, mass = self._leave_rail(t, dt, s, speed, mass, burning)
                on_rail = False
                v = exit_speed
                state = (self.rail_length * e[2], v * e[0], v * e[1], v * e[2], mass)
                t, dt = t + used, dt - used
            new, _, _ = self._free_step(t, dt, state, burning, petals)
            if new[3] <= 0.0 < state[3]:  # the apogee is inside this step
                part = dt * state[3] / (state[3] - new[3])
                for _ in range(2):  # Newton: at the apogee the vertical acceleration is about -g
                    top, _, _ = self._free_step(t, part, state, burning, petals)
                    part += top[3] / self.coast.g
                top, _, _ = self._free_step(t, part, state, burning, petals)
                return self._result(rows, top[0], t + part, exit_speed)
            state = new
        raise RuntimeError(f"still climbing after {duration} s: raise the duration")

    @staticmethod
    def _result(rows, apogee, time, exit_speed) -> dict:
        columns = {
            name: np.array(column)
            for name, column in zip(COLUMNS, zip(*rows, strict=True), strict=True)
        }
        return {"apogee": apogee, "apogee_time": time, "rail_exit_speed": exit_speed, **columns}
