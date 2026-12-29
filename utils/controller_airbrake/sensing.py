"""Accelerometer, barometer and the vertical Kalman filter, as in the library but in plain floats.

The library's versions are `models/sensors/noisy.py`, `estimation/vertical.py` and the `_Estimator`
of `simulations/control_loop.py`. Same equations and same random numbers for the same seed; the
report runs need them thousands of times. Added here: the age of the last reading of each sensor,
sensors that fail, and a barometer that is converted with the pressure profile of the day.

Filter: height h above the pad, speed up v, accelerometer bias b. The accelerometer is its input, the
barometer its measurement. It assumes that the rocket keeps the elevation of the rail.
"""

import functools
import json
import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from rocket_physics.constants import ISA_DRY_AIR_GAS_CONSTANT_J_KG_K, STANDARD_GRAVITY_M_S2
from rocket_physics.models.sensors.noisy import sensor_rng
from rocket_physics.simulations.control_loop import (
    MIN_ACCELERATION_STD,
    MIN_HEIGHT_STD,
    PAD_READINGS,
)

from utils.flight.coast import library_model

ISA = {"name": "isa", "params": {}}

# Without accelerometer the filter keeps the last acceleration. Its bias then takes up how the
# acceleration changes, as a random walk, so that the barometer alone can follow the flight.
LOST_AFTER = 0.05  # s without an accelerometer reading
# m/s^2 per square root of a second. Chosen with 12 flights each of CS1 and EU1 among 0, 3, 10, 30.
ACCELERATION_WALK = 3.0


@dataclass(frozen=True)
class Estimate:
    """What the controller sees."""

    time: float
    height: float
    speed: float
    height_std: float
    speed_std: float
    accelerometer_age: float = 0.0  # s since the last reading
    barometer_age: float = 0.0


@dataclass(frozen=True)
class ValidState:
    """The estimate is valid while its spreads are below these and at least `sensors_needed` of the
    two sensors gave a reading within its age limit."""

    height_std: float = math.inf  # m
    speed_std: float = math.inf  # m/s
    accelerometer_age: float = math.inf  # s
    barometer_age: float = math.inf  # s
    sensors_needed: int = 2

    def holds(self, estimate) -> bool:
        if not (math.isfinite(estimate.height) and math.isfinite(estimate.speed)):
            return False
        if estimate.height_std > self.height_std or estimate.speed_std > self.speed_std:
            return False
        working = [
            getattr(estimate, "accelerometer_age", 0.0) <= self.accelerometer_age + 1e-9,
            getattr(estimate, "barometer_age", 0.0) <= self.barometer_age + 1e-9,
        ]
        return sum(working) >= self.sensors_needed


class PressureProfile:
    """Pressure over altitude (m above sea level) of one atmosphere, and back."""

    STEP = 10.0  # m

    def __init__(self, atmosphere: dict):
        self.low = -500.0
        altitude = np.arange(self.low, 25000.0, self.STEP)
        state = library_model("atmosphere", atmosphere).state(altitude)
        self.minus_log = (-np.log(state.ambient_pressure)).tolist()
        self.temperatures = state.ambient_temperature.tolist()

    def pressure(self, altitude: float) -> float:
        position = (altitude - self.low) / self.STEP
        i = min(max(int(position), 0), len(self.minus_log) - 2)
        low = self.minus_log[i]
        return math.exp(-(low + (position - i) * (self.minus_log[i + 1] - low)))

    def altitude(self, pressure: float) -> float:
        value = -math.log(pressure)
        i = min(max(bisect_right(self.minus_log, value) - 1, 0), len(self.minus_log) - 2)
        low = self.minus_log[i]
        return self.low + self.STEP * (i + (value - low) / (self.minus_log[i + 1] - low))

    def height_std(self, pressure: float, spread: float) -> float:
        """What a spread of the pressure means in metres: dp R T / (p g)."""
        i = int((self.altitude(pressure) - self.low) / self.STEP)
        temperature = self.temperatures[min(max(i, 0), len(self.temperatures) - 1)]
        return (
            spread * ISA_DRY_AIR_GAS_CONSTANT_J_KG_K * temperature
            / (pressure * STANDARD_GRAVITY_M_S2)
        )  # fmt: skip


@functools.lru_cache(maxsize=8)
def _profile(atmosphere: str) -> PressureProfile:
    return PressureProfile(json.loads(atmosphere))


def pressure_profile(atmosphere: dict) -> PressureProfile:
    return _profile(json.dumps(atmosphere, sort_keys=True))


class Sensor:
    """Bias, white noise and rounding; the random numbers of the library's `NoisySensor`."""

    def __init__(self, spec: dict, seed: int, name: str, readings: int):
        noise = sensor_rng(seed, name).standard_normal(readings + 1)
        self.bias = spec.get("bias", 0.0) + spec.get("bias_std", 0.0) * float(noise[0])
        self.noise = (spec.get("noise_std", 0.0) * noise[1:]).tolist()
        self.resolution = spec.get("resolution", 0.0)
        self.next = 0

    def read(self, true: float) -> float:
        value = true + self.bias + self.noise[self.next]
        self.next += 1
        r = self.resolution
        return r * round(value / r) if r > 0.0 else value


class VerticalFilter:
    """The Kalman filter of the state (h, v, b), written out."""

    def __init__(self, acceleration_std: float, bias_std: float):
        self.variance = acceleration_std**2
        self.h = self.v = self.b = 0.0
        self.p00, self.p11, self.p22 = 0.1**2, 0.1**2, bias_std**2
        self.p01 = self.p02 = self.p12 = 0.0

    def predict(self, up: float, dt: float) -> None:
        d2 = 0.5 * dt * dt
        a = up - self.b
        self.h += self.v * dt + a * d2
        self.v += a * dt
        p00, p01, p02 = self.p00, self.p01, self.p02
        p11, p12, p22 = self.p11, self.p12, self.p22
        a00 = p00 + dt * p01 - d2 * p02
        a01 = p01 + dt * p11 - d2 * p12
        a02 = p02 + dt * p12 - d2 * p22
        a11 = p11 - dt * p12
        a12 = p12 - dt * p22
        self.p00 = a00 + dt * a01 - d2 * a02 + self.variance * d2 * d2
        self.p01 = a01 - dt * a02 + self.variance * d2 * dt
        self.p02 = a02
        self.p11 = a11 - dt * a12 + self.variance * dt * dt
        self.p12 = a12

    def update_height(self, height: float, spread: float) -> None:
        r = spread * spread
        s = self.p00 + r
        k0, k1, k2 = self.p00 / s, self.p01 / s, self.p02 / s
        wrong = height - self.h
        self.h += k0 * wrong
        self.v += k1 * wrong
        self.b += k2 * wrong
        self.p11 -= k1 * self.p01
        self.p12 -= k1 * self.p02
        self.p22 -= k2 * self.p02
        keep = r / s
        self.p00 *= keep
        self.p01 *= keep
        self.p02 *= keep


class Estimator:
    """Feeds the readings to the filter. `lost` holds the time at which a sensor stops."""

    def __init__(
        self,
        control: dict,
        seed: int,
        readings: tuple[int, int],
        rail_elevation: float,
        air: PressureProfile,
        assumed_air: PressureProfile,
        pad_altitude: float,
        lost: dict[str, float] | None = None,
    ):
        """readings     how many the accelerometer and the barometer will give at most
        air          the real pressure over altitude
        assumed_air  the one the altimeter converts with
        """
        accelerometer, barometer = control["accelerometer"], control["barometer"]
        self.accelerometer = Sensor(accelerometer, seed, "accelerometer", readings[0])
        self.barometer = Sensor(barometer, seed, "barometer", readings[1] + PAD_READINGS)
        self.filter = VerticalFilter(
            math.hypot(accelerometer.get("noise_std", 0.0), MIN_ACCELERATION_STD),
            math.hypot(accelerometer.get("bias_std", 0.0), accelerometer.get("bias", 0.0)),
        )
        self.pressure_std = barometer.get("noise_std", 0.0)
        self.sine = math.sin(math.radians(rail_elevation))
        self.air, self.assumed_air, self.pad_altitude = air, assumed_air, pad_altitude
        at_pad = air.pressure(pad_altitude)
        pad = float(np.mean([self.barometer.read(at_pad) for _ in range(PAD_READINGS)]))
        self.pad_height = assumed_air.altitude(pad)
        self.lost = {"accelerometer": math.inf, "barometer": math.inf} | (lost or {})
        self.time = 0.0
        self.up = None  # upward acceleration from the newest reading
        self.last = {"accelerometer": 0.0, "barometer": 0.0}  # times of the last readings
        self.axial = 0.0  # newest accelerometer reading

    def read_accelerometer(self, t: float, axial: float) -> None:
        if t >= self.lost["accelerometer"]:
            return
        self.axial = self.accelerometer.read(axial)
        up = self.axial * self.sine - STANDARD_GRAVITY_M_S2
        self._advance(t, up if self.up is None else 0.5 * (self.up + up))
        self.up = up
        self.last["accelerometer"] = t

    def read_barometer(self, t: float, height: float) -> None:
        if t >= self.lost["barometer"]:
            return
        pressure = self.barometer.read(self.air.pressure(self.pad_altitude + height))
        self._advance(t, self.up)
        if t - self.last["accelerometer"] > LOST_AFTER + 1e-9:
            self.filter.p22 += ACCELERATION_WALK**2 * (t - self.last["barometer"])
        measured = self.assumed_air.altitude(pressure) - self.pad_height
        spread = max(self.assumed_air.height_std(pressure, self.pressure_std), MIN_HEIGHT_STD)
        self.filter.update_height(measured, spread)
        self.last["barometer"] = t

    def estimate(self, t: float) -> Estimate:
        self._advance(t, self.up)
        return self.latest(t)

    def latest(self, t: float) -> Estimate:
        """Without moving the filter to t."""
        f = self.filter
        return Estimate(
            t, f.h, f.v, math.sqrt(max(f.p00, 0.0)), math.sqrt(max(f.p11, 0.0)),
            t - self.last["accelerometer"], t - self.last["barometer"],
        )  # fmt: skip

    def _advance(self, t: float, up: float | None) -> None:
        if up is not None and t > self.time:
            self.filter.predict(up, t - self.time)
        self.time = max(self.time, t)
