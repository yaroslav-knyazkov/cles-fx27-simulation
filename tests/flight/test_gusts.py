"""The turbulence of utils/flight/gusts.py."""

import numpy as np
import pytest

from utils.flight.gusts import gusty_wind, transverse_spectrum

LENGTH = 533.4


def test_spectrum_holds_the_variance():
    frequency = np.geomspace(1e-6, 1e2, 200_000)
    variance = np.trapezoid(transverse_spectrum(frequency, 2.0, LENGTH), frequency)
    assert variance == pytest.approx(4.0, rel=1e-3)


def test_gusts_have_the_given_mean_and_spread():
    heights = np.arange(0.0, 9000.0, 25.0)
    north, east = [], []
    for seed in range(40):
        wind = gusty_wind((3.0, -1.0), seed, 1.5, LENGTH)
        n, e = np.array([wind(0.0, h) for h in heights]).T
        north.append(n)
        east.append(e)
    assert np.mean(north) == pytest.approx(3.0, abs=0.15)
    assert np.mean(east) == pytest.approx(-1.0, abs=0.15)
    assert np.std(north) == pytest.approx(1.5, rel=0.1)


def test_same_seed_same_gust():
    first, again, other = (gusty_wind((0.0, 0.0), seed, 1.5, LENGTH)(1.0, 700.0) for seed in [1, 1, 2])
    assert first == again != other
