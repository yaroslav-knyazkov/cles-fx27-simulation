"""Turbulence of the wind along a climbing rocket, with the Dryden spectrum (MIL-F-8785C).

The rocket climbs much faster than the air changes, so it flies through a frozen field: the gust is
a function of the height only. Its horizontal components are across the path, for which the
spectrum over the spatial frequency W (rad/m) is
    S(W) = sigma^2 (L / pi) (1 + 3 (L W)^2) / (1 + (L W)^2)^2,    integral over W > 0: sigma^2.
A gust is a sum of sine waves with random phases and the amplitudes of this spectrum.
"""

import math

import numpy as np

from utils.flight.coast import Table

WAVES = 300
STEP = 5.0  # m, spacing of the table of a gust
TOP = 20000.0  # m


def transverse_spectrum(frequency: np.ndarray, sigma: float, length: float) -> np.ndarray:
    x = (length * frequency) ** 2
    return sigma**2 * length / math.pi * (1.0 + 3.0 * x) / (1.0 + x) ** 2


def gust(rng: np.random.Generator, sigma: float, length: float) -> Table:
    """One random gust component (m/s) over the height."""
    edges = np.geomspace(1e-3 / length, 200.0 / length, WAVES + 1)
    middle, width = np.sqrt(edges[:-1] * edges[1:]), np.diff(edges)
    amplitude = np.sqrt(2.0 * transverse_spectrum(middle, sigma, length) * width)
    phase = rng.uniform(0.0, 2.0 * math.pi, WAVES)
    heights = np.arange(0.0, TOP + STEP, STEP)
    values = np.zeros_like(heights)
    for a, w, p in zip(amplitude, middle, phase, strict=True):
        values += a * np.cos(w * heights + p)
    return Table(heights, values, STEP)


def gusty_wind(mean: tuple[float, float], seed: int, sigma: float, length: float):
    """(t, h) -> (North, East) wind: the constant wind `mean` plus two independent gusts."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, *b"gusts"]))
    north, east = gust(rng, sigma, length), gust(rng, sigma, length)
    return lambda t, h: (mean[0] + north(h), mean[1] + east(h))
