"""Simulate(x_k, c_fx) of the report for the unpowered flight: from a state to the apogee.

Planar point mass without thrust. The state is
    h   height above ground (m)
    vx  horizontal speed (m/s), along the direction of the air-relative motion
    vz  speed up (m/s)
With a constant wind the horizontal air-relative velocity never changes direction, so this planar
model is the same as the library's 3D point mass after burnout.

    du/dt = -(D/m) u/V,   dw/dt = -(D/m) w/V - g,   dh/dt = w,   D = rho V^2 A c_fx / 2
    c_fx = body_scale * body(M) + extension * brake_cd(M)

Mass, gravity, atmosphere and c(M) are the values of the scenario (same library models), read
into tables once. The loop is plain Python floats with RK4, so a controller can call it often.

    coast = Coast(load_case("cs1"))
    coast.apogee(h, vx, vz)                                # brake closed
    coast.apogee(h, vx, vz, extension=0.3, command=1.0)    # brake opening at max_rate
"""

import functools
import json
import math

import numpy as np
from rocket_physics import api

from utils.flight.brake import largest_opening

STEP = 0.5  # s, time step (C'Space cases: apogee within 0.01 m of a 0.005 s step)

# Range and spacing of the atmosphere tables (m above ground).
H_LOW, H_HIGH, H_STEP = -100.0, 20000.0, 10.0
MACH_STEP = 0.001


class Table:
    """y(x) by linear interpolation on an evenly spaced grid (fast lookup). Ends are held."""

    def __init__(self, x, y, step: float = MACH_STEP):
        x = np.asarray(x, dtype=float)
        count = int(math.ceil((x[-1] - x[0]) / step - 1e-9)) + 1
        grid = x[0] + step * np.arange(count)
        self.start = float(x[0])
        self.scale = 1.0 / step
        self.values = np.interp(grid, x, y).tolist()
        self.last = len(self.values) - 1

    def __call__(self, x: float) -> float:
        position = (x - self.start) * self.scale
        if position <= 0.0:
            return self.values[0]
        if position >= self.last:
            return self.values[self.last]
        i = int(position)
        low = self.values[i]
        return low + (position - i) * (self.values[i + 1] - low)


def library_model(family: str, selection: dict):
    """The library's model that a scenario table {name, params} selects."""
    info = next(m for m in api.list_models(family) if m.name == selection["name"])
    return info.factory(info.config_model(**selection.get("params", {})))


@functools.lru_cache(maxsize=8)  # each flight may have its own atmosphere
def _atmosphere_tables(atmosphere: str, elevation: float) -> tuple[Table, Table]:
    """Density and speed of sound over height above ground."""
    heights = np.arange(H_LOW, H_HIGH + H_STEP, H_STEP)
    state = library_model("atmosphere", json.loads(atmosphere)).state(elevation + heights)
    return (
        Table(heights, state.density, H_STEP),
        Table(heights, state.speed_of_sound, H_STEP),
    )


def wind_of(scenario: dict) -> tuple[float, float]:
    """(North, East) velocity of the scenario's wind (constant winds only)."""
    wind = library_model("wind", scenario["environment"]["wind"])
    north, east, _ = wind.velocity(np.array([0.0]), np.asarray(0.0))[0]
    return float(north), float(east)


def linearised_body(coast: "Coast", mach_0: float) -> Table:
    """D1: the rocket's drag linearised about mach_0, c0 + cM (M - M0)."""
    c0 = coast.body(mach_0)
    slope = (coast.body(mach_0 + 0.05) - coast.body(mach_0 - 0.05)) / 0.1
    mach = np.arange(0.0, 3.0 + MACH_STEP, MACH_STEP)
    return Table(mach, c0 + slope * (mach - mach_0))


def flight_states(result, scenario: dict) -> dict[str, np.ndarray]:
    """The states {t, h, vx, vz} of a library flight; vx is the horizontal speed through the air.
    A 2D flight feels only the wind in its plane, the vertical plane of the rail."""
    north_wind, east_wind = wind_of(scenario)
    if scenario["dynamics"] == "planar":
        azimuth = math.radians(scenario["site"]["rail_azimuth"])
        along = north_wind * math.cos(azimuth) + east_wind * math.sin(azimuth)
        north_wind, east_wind = along * math.cos(azimuth), along * math.sin(azimuth)
    y = result.trajectory.y[0]  # columns: position (N, E, Down), velocity (N, E, Down), mass, ...
    return {
        "t": np.asarray(result.trajectory.t),
        "h": -y[:, 2],
        "vx": np.hypot(y[:, 3] - north_wind, y[:, 4] - east_wind),
        "vz": -y[:, 5],
    }


class Coast:
    """The predictor for one rocket (one scenario dict)."""

    def __init__(self, scenario: dict, *, step: float = STEP, q_limit: float = math.inf):
        """q_limit: dynamic pressure (Pa) above which the brake opens less (utils/flight/brake.py)"""
        self.q_limit = q_limit
        rocket = scenario["rocket"]
        if rocket["aero"]["name"] != "tabulated":
            raise NotImplementedError("Coast needs rocket.aero 'tabulated' (a c(M) table)")
        environment = scenario["environment"]
        elevation = scenario["site"]["elevation"]
        gravity = library_model("gravity_magnitude", environment["gravity"]["magnitude"])

        self.step = step
        self.steps = 0  # integration steps taken so far, a computer-independent measure of cost
        self.mass = float(rocket["dry_mass"])  # after burnout
        self.area = float(rocket["reference_area"])
        self.g = float(gravity.magnitude(np.array([elevation]))[0])
        self.density, self.sound = _atmosphere_tables(
            json.dumps(environment["atmosphere"], sort_keys=True), elevation
        )
        self.body = Table(rocket["aero"]["params"]["mach"], rocket["aero"]["params"]["cx"])

        brake = scenario.get("airbrake")
        self.max_rate = math.inf
        self.max_extension = 1.0
        self.brake_cd = None  # brake drag fully open, on the reference area (table over Mach)
        if brake is not None:
            self.max_rate = float(brake["max_rate"])
            self.max_extension = float(brake.get("max_extension", 1.0))
            kind, params = brake["drag"]["name"], brake["drag"]["params"]
            if kind == "constant":
                self.brake_cd = Table([0.0, 5.0], [params["delta_cd"]] * 2, 0.01)
            elif kind == "linearized":
                self.brake_cd = Table(params["mach"], params["slope"], 0.01)
            else:
                raise NotImplementedError(f"Coast cannot read the brake drag '{kind}' yet")

    def mach(self, h: float, vx: float, vz: float) -> float:
        return math.hypot(vx, vz) / self.sound(h)

    def largest_opening(self, h: float, vx: float, vz: float) -> float:
        """How far the brake may open in this state."""
        if self.q_limit == math.inf:
            return 1.0
        return largest_opening(0.5 * self.density(h) * (vx * vx + vz * vz), self.q_limit)

    def apogee(
        self,
        h: float,
        vx: float,
        vz: float,
        *,
        extension: float = 0.0,
        command: float | None = None,
        brake_cd=None,
        body=None,
        body_scale: float = 1.0,
        wind: float = 0.0,
    ) -> float:
        """Height above ground (m) of the apogee reached from the state.

        extension  brake opening now, 0 closed to 1 open
        command    opening it moves to at max_rate (None: it stays where it is)
        brake_cd   drag of the fully open brake on the reference area, a number or a function of
                   Mach (None: the brake of the scenario)
        body       drag of the rocket as a function of Mach (None: the scenario's c(M))
        wind       constant wind along the horizontal motion (m/s), taken off vx
        """
        return self._run(h, vx - wind, vz, extension, command, brake_cd, body, body_scale, None)[0]

    def advance(
        self,
        duration: float,
        h: float,
        vx: float,
        vz: float,
        *,
        extension: float = 0.0,
        command: float | None = None,
    ) -> tuple[float, float, float]:
        """The state (h, vx, vz) `duration` seconds later (at the apogee if that comes first),
        with the brake moving from `extension` towards `command`."""
        return self._run(h, vx, vz, extension, command, None, None, 1.0, None, duration)

    def trajectory(
        self,
        h: float,
        vx: float,
        vz: float,
        *,
        extension: float = 0.0,
        command: float | None = None,
        brake_cd=None,
        body=None,
        body_scale: float = 1.0,
        wind: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Like `apogee`, but every step {t (from the state), h, vx (air), vz, extension}."""
        rows = []
        self._run(h, vx - wind, vz, extension, command, brake_cd, body, body_scale, rows)
        t, h_, u, w, delta = (np.array(column) for column in zip(*rows, strict=True))
        delta = np.minimum(delta, [self.largest_opening(*state[1:4]) for state in rows])
        return {"t": t, "h": h_, "vx": u, "vz": w, "extension": delta}

    def _run(
        self, h, u, w, extension, command, brake_cd, body, body_scale, rows, duration=math.inf
    ):
        """Integrate to the apogee or for `duration` seconds: (h, u, w) at the end."""
        if body is None:
            body = self.body
        if brake_cd is None:
            brake_cd = self.brake_cd
        if command is None:
            command = extension
        command = min(max(command, 0.0), self.max_extension)
        if brake_cd is None:
            if extension > 0.0 or command > 0.0:
                raise ValueError("no brake: give brake_cd or a scenario with an airbrake")
            brake_cd = 0.0
        constant = brake_cd if not callable(brake_cd) else None

        rate = math.copysign(self.max_rate, command - extension)
        move_time = 0.0 if command == extension else abs(command - extension) / self.max_rate
        if move_time == 0.0:
            extension = command  # infinitely fast brake

        density, sound, g = self.density, self.sound, self.g
        half_area_per_mass = 0.5 * self.area / self.mass
        q_limit = self.q_limit

        def derivative(height, u, w, delta):
            speed = math.sqrt(u * u + w * w)
            mach = speed / sound(height)
            rho = density(height)
            cd = body_scale * body(mach)
            if delta:
                q = 0.5 * rho * speed * speed
                if q > q_limit:
                    delta = min(delta, q_limit / q)
                cd += delta * (constant if constant is not None else brake_cd(mach))
            factor = half_area_per_mass * rho * cd * speed  # (D/m) / V
            return -factor * u, -factor * w - g

        def position(time):
            return command if time >= move_time else extension + rate * time

        def rk4(h, u, w, t, dt):
            d0 = position(t)
            d1 = position(t + 0.5 * dt)
            d2 = position(t + dt)
            au1, aw1 = derivative(h, u, w, d0)
            h2, u2, w2 = h + 0.5 * dt * w, u + 0.5 * dt * au1, w + 0.5 * dt * aw1
            au2, aw2 = derivative(h2, u2, w2, d1)
            h3, u3, w3 = h + 0.5 * dt * w2, u + 0.5 * dt * au2, w + 0.5 * dt * aw2
            au3, aw3 = derivative(h3, u3, w3, d1)
            h4, u4, w4 = h + dt * w3, u + dt * au3, w + dt * aw3
            au4, aw4 = derivative(h4, u4, w4, d2)
            sixth = dt / 6.0
            return (
                h + sixth * (w + 2.0 * w2 + 2.0 * w3 + w4),
                u + sixth * (au1 + 2.0 * au2 + 2.0 * au3 + au4),
                w + sixth * (aw1 + 2.0 * aw2 + 2.0 * aw3 + aw4),
            )

        t = 0.0
        if rows is not None:
            rows.append((t, h, u, w, position(t)))
        while w > 0.0 and duration - t > 1e-9:
            dt = min(self.step, duration - t)
            if t < move_time < t + dt:
                dt = move_time - t  # end a step where the brake stops moving
            self.steps += 1
            new = rk4(h, u, w, t, dt)
            if new[2] <= 0.0:  # the apogee is inside this step
                dt *= w / (w - new[2])
                new = rk4(h, u, w, t, dt)
                t += dt
                h, u, w = new
                if rows is not None:
                    rows.append((t, h, u, w, position(t)))
                break
            t += dt
            h, u, w = new
            if rows is not None:
                rows.append((t, h, u, w, position(t)))
        return h, u, w
