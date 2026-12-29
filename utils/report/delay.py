"""Task 2.2: what the delay of the controller costs, on the nominal flight with ideal sensors."""

from utils.controller_airbrake.closed_loop import fly, fly_uncontrolled, make_setup

# (name, calls per second, delay s, compensated). The delay may not exceed one period, so the
# three slow rows share 2 Hz, the fastest rate that allows 0.5 s.
ROWS = [
    ("no delay", 2.0, 0.0, True),
    ("0.5 s, not compensated", 2.0, 0.5, False),
    ("0.5 s, compensated", 2.0, 0.5, True),
    ("no delay", 10.0, 0.0, True),
    ("0.1 s, not compensated", 10.0, 0.1, False),
    ("0.1 s, compensated", 10.0, 0.1, True),
]


def study(case: str, airbrake: str, law: str, shares: list[float]) -> tuple[dict, list[dict]]:
    """(apogees with closed and fully open petals, one row per target and delay).

    A target is the apogee with closed petals minus a share of what the petals can take away."""
    plain = make_setup(case, "ideal", model="point", airbrake=airbrake)
    free = fly_uncontrolled(plain, plain["scenario"])
    closed, open_ = free["apogee_m"], free["apogee_full_brake_m"]
    rows = []
    for share in shares:
        target = closed - share * (closed - open_)
        for name, rate, latency, compensated in ROWS:
            setup = make_setup(
                case, "ideal", target=target, model="point", airbrake=airbrake,
                rate_hz=rate, latency_s=latency, delay_compensation=compensated,
            )  # fmt: skip
            flight = fly(setup, law, setup["scenario"])
            rows.append(
                {
                    "airbrake": airbrake,
                    "share_of_authority": share,
                    "target_m": target,
                    "rate_hz": rate,
                    "delay": name,
                    "apogee_m": flight["apogee_m"],
                    "error_m": flight["error_m"],
                    "petal_movement_strokes": flight["petal_movement"],
                }
            )
    return {"airbrake": airbrake, "closed_m": closed, "open_m": open_}, rows
