"""The cost of the C2 gains and the choice of a common pair."""

import numpy as np
import pytest

from utils.controller_airbrake.tuning import cost
from utils.report import tuning


def test_errors_below_the_target_count_more():
    flown = np.array([[[-10.0, 1.0]], [[10.0, 1.0]]])  # two flights, one pair of gains
    assert cost(flown, weight=100.0) == pytest.approx([200.0])
    assert cost(flown, weight=100.0, low_factor=4.0) == pytest.approx([(400 + 100) / 2 + 100.0])


def test_common_gains_weigh_every_rocket_the_same():
    def row(j):
        return {"J_m2": j, "flights": 1.0, "e95_m": 1.0}

    grid = {
        ("slow", "one_set", 1.0): {
            (8.0, 0.0): row(10.0) | {"k_p_factor": 8.0, "k_d_factor_s": 0.0},
            (16.0, 0.0): row(30.0) | {"k_p_factor": 16.0, "k_d_factor_s": 0.0},
        },
        ("fast", "one_set", 1.0): {
            (8.0, 0.0): row(1100.0) | {"k_p_factor": 8.0, "k_d_factor_s": 0.0},
            (16.0, 0.0): row(1000.0) | {"k_p_factor": 16.0, "k_d_factor_s": 0.0},
        },
    }
    assert tuning.common_rows(grid)[0]["k_p_factor"] == 8.0
    fast = tuning.best_rows(grid)[1]
    assert fast["k_p_factor"] == 16.0 and fast["j_common_m2"] == 1100.0
