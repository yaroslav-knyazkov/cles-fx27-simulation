"""The control loop around plant A: sensors -> filter -> controller -> petals, each at its own rate.

The library's `FlightControl` (simulations/control_loop.py) in plain floats, for utils/flight/plant.py.
The controller starts at `start_time` and every period after it. Its answer reaches the petals one
latency later. At the first start with an estimated speed <= 0 after climbing, the petals are
closed and the loop ends.
"""

import math

from utils.controller_airbrake.sensing import Estimator, ValidState, pressure_profile
from utils.flight.brake import Petals

SAME_TIME = 1e-9  # s
# Order of events at the same moment: a result arrives before anything starts.
ARRIVES, ACCELEROMETER, BAROMETER, CONTROLLER = range(4)


class Loop:
    def __init__(
        self,
        scenario: dict,
        controller,
        *,
        start_time: float,
        assumed_atmosphere: dict | None = None,
        q_limit: float = math.inf,
        lost: dict[str, float] | None = None,
        blocked: float | None = None,
        detector=None,
        valid: ValidState | None = None,
    ):
        """controller          `estimate -> extension`
        start_time          s, the first start of the controller
        assumed_atmosphere  what the altimeter converts the pressure with (None: the real one)
        q_limit             Pa, limit of the opening (utils/flight/brake.py)
        lost                times at which a sensor stops, e.g. {"barometer": 5.0}
        blocked             the opening at which the petals are stuck from start_time on
        valid               when the estimate may end the loop (None: always)
        detector            called with (t, axial reading, estimate) at every accelerometer reading
        """
        self.scenario, self.controller = scenario, controller
        self.start_time, self.lost, self.blocked = start_time, lost, blocked
        self.detector, self.valid = detector, valid or ValidState()
        self.assumed = assumed_atmosphere or scenario["environment"]["atmosphere"]
        brake = scenario["airbrake"]
        self.petals = Petals(brake["max_rate"], brake.get("max_extension", 1.0), q_limit)
        self.command = 0.0  # the newest one the petals were given
        self.log = {
            name: [] for name in ["height", "speed", "height_std", "speed_std"]
        }  # one value per step of the flight, after the end of the loop NaN
        self.climbing = self.ended = False

    def times(self, duration: float) -> list[float]:
        """All moments at which something happens, for the time grid of the flight."""
        control = self.scenario["control"]
        rate, latency = control["sample_rate_hz"], control["latency"]
        if latency > 1.0 / rate + SAME_TIME:
            raise ValueError("the latency must not be longer than one period")
        events, counts = [], []
        for kind, name in [(ACCELEROMETER, "accelerometer"), (BAROMETER, "barometer")]:
            sensor_rate = control[name].get("sample_rate_hz") or rate
            count = int(duration * sensor_rate + SAME_TIME) + 1
            counts.append(count)
            events += [(k / sensor_rate, kind) for k in range(count)]
        for k in range(int((duration - self.start_time) * rate + SAME_TIME) + 1):
            start = self.start_time + k / rate
            events.append((start, CONTROLLER))
            if latency > 0.0 and start + latency <= duration:
                events.append((start + latency, ARRIVES))
        self.latency = latency
        self.events = sorted(events, key=lambda event: (round(event[0] / SAME_TIME), event[1]))
        self.next = 0
        self.answers = []  # computed, on their way to the petals

        site, air = self.scenario["site"], self.scenario["environment"]["atmosphere"]
        self.estimator = Estimator(
            control, self.scenario["seed"], tuple(counts), site["rail_elevation"],
            pressure_profile(air), pressure_profile(self.assumed), site["elevation"], self.lost,
        )  # fmt: skip
        return [time for time, _ in self.events]

    def before_step(self, t: float, height: float, speed: float, axial: float, q: float) -> None:
        """Everything that falls due up to t. The true state is only for the sensors.

        axial: specific force along the rocket axis, what an ideal accelerometer reads."""
        while self.next < len(self.events) and self.events[self.next][0] <= t + SAME_TIME:
            time, kind = self.events[self.next]
            self.next += 1
            if kind == ACCELEROMETER:
                self.estimator.read_accelerometer(time, axial)
                if self.detector is not None:
                    self.detector(time, self.estimator.axial, self.estimator.latest(time))
            elif kind == BAROMETER:
                self.estimator.read_barometer(time, height)
            elif kind == ARRIVES:
                self._send(time, self.answers.pop(0), q)
            else:
                answer = self._compute(time)
                if self.latency > 0.0:
                    self.answers.append(answer)
                else:
                    self._send(time, answer, q)
        estimate = self.estimator.latest(t)
        for name, values in self.log.items():
            values.append(math.nan if self.ended else getattr(estimate, name))

    def _compute(self, time: float) -> float | None:
        if self.ended:
            return None
        if self.blocked is not None:
            self.petals.blocked = self.blocked
        estimate = self.estimator.estimate(time)
        if not self.valid.holds(estimate):  # it cannot tell where the apogee is
            return self.controller(estimate)
        if estimate.speed > 0.0:
            self.climbing = True
        elif self.climbing:
            self.ended = True
            return 0.0
        return self.controller(estimate)

    def _send(self, time: float, answer: float | None, q: float) -> None:
        if answer is not None:
            self.command = answer
            self.petals.command(time, answer, q)
