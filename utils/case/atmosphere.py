"""An atmosphere that differs from the ISA, as a model of our own in the library's catalogue.

    [atmosphere]
    name = "isa-offset"
    params = { temperature_offset_k = 10.0 }

The temperature is the ISA's plus one offset at every height. The pressure at sea level is the
ISA's and follows from the hydrostatic balance with that temperature, so a warm day has a higher
pressure and a lower density aloft. In a layer with lapse rate L the pressure is
    p = p_b ((T_b + dT + L (h - h_b)) / (T_b + dT)) ^ (-g / (L R)),   exp(...) if L = 0.

The library's own Monte Carlo (`run_monte_carlo`) refuses models that are not its own, so only the
flights that are run one by one can use this one, and it is only registered when it is needed
(`register`, called by utils/case/uncertainty.py): once it is, that Monte Carlo runs without workers.
"""

import numpy as np
import pydantic
from rocket_physics import api
from rocket_physics.constants import (
    ISA_DRY_AIR_GAS_CONSTANT_J_KG_K as GAS_CONSTANT,
)
from rocket_physics.constants import (
    ISA_SEA_LEVEL_PRESSURE_PA as SEA_LEVEL_PRESSURE,
)
from rocket_physics.constants import (
    ISA_SEA_LEVEL_TEMPERATURE_K as SEA_LEVEL_TEMPERATURE,
)
from rocket_physics.constants import ISA_SPECIFIC_HEAT_RATIO as GAMMA
from rocket_physics.constants import STANDARD_GRAVITY_M_S2 as GRAVITY
from rocket_physics.models.protocols import AtmosphereState

NAME = "isa-offset"
# Base height (m) and lapse rate (K/m) of the ISA layers up to 32 km.
LAYERS = [(0.0, -0.0065), (11000.0, 0.0), (20000.0, 0.0010)]


class IsaOffsetConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    temperature_offset_k: float = 0.0


class IsaOffset:
    """Temperature, pressure, density and speed of sound at an altitude (m above sea level)."""

    def __init__(self, config: IsaOffsetConfig) -> None:
        self.bases = []  # (height, lapse rate, temperature, pressure) at the bottom of a layer
        temperature = SEA_LEVEL_TEMPERATURE + config.temperature_offset_k
        pressure = SEA_LEVEL_PRESSURE
        for (low, lapse), (high, _) in zip(LAYERS, [*LAYERS[1:], (np.inf, 0.0)], strict=True):
            layer = (low, lapse, temperature, pressure)
            self.bases.append(layer)
            if np.isfinite(high):
                t, p = self._in_layer(layer, np.array(high))
                temperature, pressure = float(t), float(p)

    @staticmethod
    def _in_layer(layer: tuple, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        low, lapse, base_temperature, base_pressure = layer
        rise = height - low
        if lapse == 0.0:
            temperature = np.full_like(rise, base_temperature)
            exponent = -GRAVITY * rise / (GAS_CONSTANT * base_temperature)
            return temperature, base_pressure * np.exp(exponent)
        temperature = base_temperature + lapse * rise
        ratio = temperature / base_temperature
        return temperature, base_pressure * ratio ** (-GRAVITY / (lapse * GAS_CONSTANT))

    def state(self, altitude: np.ndarray) -> AtmosphereState:
        height = np.asarray(altitude, dtype=float)
        temperature, pressure = self._in_layer(self.bases[0], np.minimum(height, 11000.0))
        for layer in self.bases[1:]:
            above = height > layer[0]
            t, p = self._in_layer(layer, np.maximum(height, layer[0]))
            temperature = np.where(above, t, temperature)
            pressure = np.where(above, p, pressure)
        return AtmosphereState(
            density=pressure / (GAS_CONSTANT * temperature),
            ambient_pressure=pressure,
            ambient_temperature=temperature,
            speed_of_sound=np.sqrt(GAMMA * GAS_CONSTANT * temperature),
        )


def register() -> None:
    """Add the model to the library's catalogue, once per process."""
    if NAME not in {model.name for model in api.list_models("atmosphere")}:
        api.register_model(
            "atmosphere", NAME, IsaOffset, config_model=IsaOffsetConfig, title="ISA + offset"
        )
