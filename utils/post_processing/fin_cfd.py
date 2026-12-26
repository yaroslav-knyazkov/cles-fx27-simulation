"""CFD data of one named fin (data/aerodynamics/fin_cfd_*.csv): lift, centre of pressure, drag."""

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocket_physics.config.geometry import VehicleGeometry

DIMENSIONS = {  # CFD file header key -> geometry key
    "semispan_m": "semispan",
    "root_chord_m": "root_chord",
    "tip_chord_m": "tip_chord",
    "sweep_m": "sweep_length",
    "thickness_m": "thickness",
}


@dataclass(frozen=True)
class CfdFin:
    """The whole rocket with one named fin."""

    path: Path
    rocket: str  # config/rockets/<rocket>.toml
    name: str
    dimensions: dict  # geometry key -> m
    reference_area: float
    mach: np.ndarray
    cn_alpha: np.ndarray  # per rad, whole rocket
    x_cp: np.ndarray  # m from the nose tip
    cx: np.ndarray | None
    synthetic: bool

    def scale(self, geometry: VehicleGeometry) -> float:
        return self.reference_area / geometry.reference_area

    def check(self, geometry: VehicleGeometry, mach: np.ndarray) -> None:
        """Refuse another fin, a CP outside the rocket and extrapolation."""
        for key, value in self.dimensions.items():
            if not math.isclose(getattr(geometry.fins, key), value, abs_tol=1e-5):
                raise ValueError(f"{self.path.name} is for another fin ({key} = {value})")
        if np.any(self.x_cp > geometry.total_length):
            raise ValueError(f"{self.path.name}: x_cp behind the rocket")
        if mach.min() < self.mach[0] - 1e-9 or mach.max() > self.mach[-1] + 1e-9:
            raise ValueError(
                f"{self.path.name} covers Mach {self.mach[0]:g} to {self.mach[-1]:g}; the flight "
                f"needs Mach {mach.min():.3f} to {mach.max():.3f}. No extrapolation"
            )


def read_cfd_fin(path: Path, rocket: str) -> CfdFin:
    """Header lines '# key = value' (rocket, fin, the five dimensions, reference_area_m2), then the
    columns mach,cn_alpha_per_rad,x_cp_m[,cx]. A file of another rocket than `rocket` is refused:
    the same fin on another body gives other values."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CFD fin file not found: {path}")
    header, rows = {}, []
    synthetic = "SYNTHETIC" in path.name.upper()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("#"):
            synthetic = synthetic or "SYNTHETIC" in line.upper()
            key, equals, value = line.lstrip("# ").partition("=")
            if equals:
                header[key.strip()] = value.strip()
        elif line:
            rows.append([cell.strip() for cell in line.split(",")])
    missing = [k for k in ["rocket", "fin", "reference_area_m2", *DIMENSIONS] if k not in header]
    if missing:
        raise ValueError(f"{path}: header lines missing: {missing}")
    if header["rocket"] != rocket:
        raise ValueError(f"{path}: made for rocket '{header['rocket']}', not for '{rocket}'")
    columns = ["mach", "cn_alpha_per_rad", "x_cp_m", "cx"]
    if not rows or rows[0] not in (columns, columns[:3]):
        raise ValueError(f"{path}: the column line must be '{','.join(columns[:3])}[,cx]'")
    if len(rows) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{path}: two or more complete rows are needed")
    table = np.array(rows[1:], dtype=float).T
    area = float(header["reference_area_m2"])
    mach, cn_alpha, x_cp = table[:3]
    cx = table[3] if len(table) == 4 else None
    if not (np.all(np.isfinite(table)) and math.isfinite(area) and area > 0):
        raise ValueError(f"{path}: every number must be finite, the area > 0")
    if mach[0] < 0 or np.any(np.diff(mach) <= 0):
        raise ValueError(f"{path}: Mach must be ascending and not negative")
    if np.any(cn_alpha <= 0) or np.any(x_cp <= 0):
        raise ValueError(f"{path}: cn_alpha and x_cp must be > 0")
    if cx is not None and (np.any(cx <= 0) or np.any(cx > 3)):
        raise ValueError(f"{path}: cx must be between 0 and 3")
    dimensions = {key: float(header[name]) for name, key in DIMENSIONS.items()}
    name = header["fin"]
    return CfdFin(path, rocket, name, dimensions, area, mach, cn_alpha, x_cp, cx, synthetic)


def with_cfd_drag(scenario: dict, cfd: CfdFin | None) -> dict:
    """A copy that flies the drag of the file, or the scenario itself if there is none."""
    if cfd is None or cfd.cx is None:
        return scenario
    flown = copy.deepcopy(scenario)
    scale = cfd.reference_area / flown["rocket"]["reference_area"]
    flown["rocket"]["aero"]["params"] = {
        "mach": cfd.mach.tolist(),
        "cx": (scale * cfd.cx).tolist(),
    }
    return flown


def cx_table(scenario: dict) -> tuple[list, list]:
    table = scenario["rocket"]["aero"]["params"]
    return table["mach"], table["cx"]
