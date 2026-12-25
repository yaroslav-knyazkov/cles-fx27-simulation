"""Drag coefficient over Mach number, c(M), for a rocket.

A rocket's config says where it comes from:
- aero = "openrocket": computed from the geometry by the library's OpenRocket-style build-up.
- aero = "cfd":        read from data/aerodynamics/<cfd_file> (columns mach,cx).
Both are passed to the library as its "tabulated" aerodynamics model.

The "openrocket" table is an interim bridge, because the library cannot yet select that model in
a flight. Limits:
- Reynolds number is taken at sea-level ISA for the whole flight, not at the current altitude.
- It is the coasting drag: the lower base drag while the motor burns is not included.
- Zero angle of attack only.
"""

from pathlib import Path

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry
from rocket_physics.models.aerodynamics.openrocket.buildup import drag_buildup
from rocket_physics.models.aerodynamics.openrocket.flow import FlowReference

CFD_FOLDER = Path(__file__).resolve().parent.parent / "data" / "aerodynamics"

# Sea-level ISA air.
DENSITY = 1.225  # kg/m^3
SPEED_OF_SOUND = 340.294  # m/s
VISCOSITY = 1.789e-5  # Pa s

# 0.05 to 3.0 (EuRoC flights reach about Mach 2.3). Outside, the end values are held.
MACH = np.linspace(0.05, 3.0, 296)  # steps of 0.01


def openrocket_cx(geometry: VehicleGeometry, mach: np.ndarray) -> np.ndarray:
    """OpenRocket-style drag coefficient at each Mach number."""
    flow = FlowReference.explicit(
        density=DENSITY,
        speed_of_sound=SPEED_OF_SOUND,
        dynamic_viscosity=VISCOSITY,
        reference_length=geometry.total_length,
    )
    return drag_buildup(geometry, flow, mach).total


def read_cfd(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """A CFD table with the header line `mach,cx`."""
    if not path.is_file():
        raise FileNotFoundError(f"CFD drag table not found: {path}")
    with path.open() as file:
        header = file.readline().strip()
    if header.replace(" ", "") != "mach,cx":
        raise ValueError(f"{path}: the first line must be 'mach,cx', got '{header}'")
    mach, cx = np.loadtxt(path, delimiter=",", skiprows=1, unpack=True, ndmin=2)
    if np.any(np.diff(mach) <= 0):
        raise ValueError(f"{path}: mach must be ascending")
    return mach, cx


def aero_selection(rocket: dict, geometry: VehicleGeometry, where: str) -> dict:
    """The library's `rocket.aero` table for a rocket config."""
    source = rocket.get("aero")
    if source == "openrocket":
        mach, cx = MACH, openrocket_cx(geometry, MACH)
    elif source == "cfd":
        if "cfd_file" not in rocket:
            raise KeyError(f"'cfd_file' is missing in {where} (needed with aero = \"cfd\")")
        mach, cx = read_cfd(CFD_FOLDER / rocket["cfd_file"])
    else:
        raise ValueError(f'{where}: aero must be "openrocket" or "cfd", got {source!r}')
    return {"name": "tabulated", "params": {"mach": mach.tolist(), "cx": cx.tolist()}}
