"""QA: independent checks of fin sizing (hand Barrowman, plate integration, NACA TN 4197, damping,
CFD file and config refusal). Fast: no planar flights."""

import csv
import math

import numpy as np
import pytest
from rocket_physics.config.geometry import VehicleGeometry

from utils.case.load_case import load_case
from utils.paths import ROOT
from utils.post_processing import fin_cfd, fin_flight, fin_mass, fin_models, fin_settings

SETTINGS = fin_settings.load_settings()
DENSITY = SETTINGS["material"]["density"]
CFD_FILE = ROOT / "data" / "aerodynamics" / "fin_cfd_cs1_present_SYNTHETIC.csv"


def test_fin_set_against_a_fine_plate_integration():
    geometry = load_case("cs1")["rocket"]["geometry"]
    f = geometry["fins"] | {"root_chord": 0.09, "tip_chord": 0.03, "sweep_length": 0.07}
    geometry = geometry | {"fins": f}
    radius = VehicleGeometry.model_validate(geometry).fin_root_radius
    n = 600
    y = (np.arange(n) + 0.5) / n * f["semispan"]
    chord = f["root_chord"] + (f["tip_chord"] - f["root_chord"]) * y / f["semispan"]
    x = (
        f["station"]
        + (f["sweep_length"] * y / f["semispan"])[:, None]
        + chord[:, None] * ((np.arange(n) + 0.5) / n)[None, :]
    )
    dm = DENSITY * f["thickness"] * (chord * f["semispan"] / n**2)[:, None] * np.ones_like(x)
    mass = dm.sum()
    cg = (dm * x).sum() / mass
    inertia = sum(
        (dm * ((x - cg) ** 2 + ((radius + y) * math.sin(2 * math.pi * k / 3))[:, None] ** 2)).sum()
        for k in range(3)
    )
    body = fin_mass.fin_set(geometry, DENSITY)
    assert body.mass == pytest.approx(3 * mass, rel=1e-5)
    assert body.cg == pytest.approx(cg, rel=1e-5)
    assert body.inertia == pytest.approx(inertia, rel=1e-4)


@pytest.mark.parametrize("case", ["cs1", "cs2a", "cs2b"])
def test_normal_force_at_mach_zero_is_barrowman(case):
    g = load_case(case)["rocket"]["geometry"]
    d = g["nose"]["base_diameter"]
    fins = g["fins"]
    s, cr, ct, sw = (fins[k] for k in ["semispan", "root_chord", "tip_chord", "sweep_length"])
    terms = [(2.0, 0.5 * g["nose"]["length"])]  # LD-Haack nose: volume = half the cylinder
    x = g["nose"]["length"]
    radius = d / 2
    for name in ["forward_tube", "mid_transition", "aft_tube", "tail_transition"]:
        if name not in g:
            continue
        part = g[name]
        if "fore_diameter" in part:
            d1, d2 = part["fore_diameter"], part["aft_diameter"]
            r = d1 / d2
            station = x + part["length"] / 3 * (1 + (1 - r) / (1 - r * r))
            terms.append((2 * ((d2 / d) ** 2 - (d1 / d) ** 2), station))
        else:
            radius = part["diameter"] / 2
        x += part["length"]
    mid_chord = math.hypot(s, sw + (ct - cr) / 2)
    cn = 4 * 3 * (s / d) ** 2 / (1 + math.sqrt(1 + (2 * mid_chord / (cr + ct)) ** 2))
    cn *= 1 + radius / (s + radius)
    station = fins["station"] + sw / 3 * (cr + 2 * ct) / (cr + ct)
    station += (cr + ct - cr * ct / (cr + ct)) / 6
    terms.append((cn, station))
    total = sum(a for a, _ in terms)
    slope, x = fin_models.lift(VehicleGeometry.model_validate(g), np.array([0.0]))
    got = fin_models.total_normal(slope, x)
    assert got[0][0] == pytest.approx(total, rel=1e-3)
    assert got[1][0] == pytest.approx(sum(a * b for a, b in terms) / total, rel=1e-3)


def test_flutter_speed_is_naca_tn_4197_with_its_constant():
    """TN 4197: (V/a)^2 = G / (39.3 A^3/((t/c)^3 (A+2)) * (taper+1)/2 * p/p0), 39.3 in psi."""
    a, p, g, s, cr, ct, t = 330.0, 80e3, 5e9, 0.08, 0.1, 0.05, 0.0025
    aspect = s**2 / (s * (cr + ct) / 2)
    psi = 6894.757
    denominator = 39.3 * psi * aspect**3 / ((t / cr) ** 3 * (aspect + 2)) * (ct / cr + 1) / 2
    expected = a * math.sqrt(g / (denominator * p / 101325.0))
    assert fin_models.flutter_speed(a, p, g, s, cr, ct, t) == pytest.approx(expected, rel=2e-3)


def test_reported_damping_is_c_over_2_sqrt_k_and_the_test_aid_is_the_short_period_root():
    design = fin_mass.load_mass_model("cs1", DENSITY).apply(load_case("cs1", model="point"))
    found = fin_flight.analyse(design, SETTINGS)
    s = found.series
    k, z = s["k"][0], s["z"][0]
    omega, zeta = found.linear_at(s["t_s"][0], found.values["c_mq_rail"])
    c = 2 * zeta * omega - z
    root = max(np.linalg.eigvals([[-z, 1.0], [-k, -c]]), key=lambda v: v.imag)
    assert zeta == pytest.approx(-root.real / abs(root), rel=1e-6)
    assert s["damping_ratio"][0] == pytest.approx(c / (2 * math.sqrt(k)), rel=1e-6)


@pytest.mark.parametrize("case", ["cs1", "cs2a", "cs2b"])
def test_grid_verdicts_follow_the_written_columns(case):
    path = ROOT / "output" / case / "point" / "fin_sizing" / "grid.csv"
    if not path.is_file():
        pytest.skip("run runs.post_processing.fin_sizing first")
    with path.open() as file:
        for row in csv.DictReader(file):
            values = {k: float(row[k]) for _, k, _, _ in fin_settings.CHECKS if k in row}
            assert fin_settings.acceptance(values, SETTINGS["criterion"]) == row["failed"].split()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("mach,cn_alpha_per_rad,x_cp_m,cx", "mach,x_cp_m,cn_alpha_per_rad,cx"),
        ("0.2,6.725", "0.05,6.725"),
        ("0.3,6.766", "0.3,nan"),
        ("0.3,6.766", "0.3,-6.766"),
        ("# fin = present", "# nothing"),
    ],
)
def test_bad_cfd_file_is_refused(tmp_path, old, new):
    text = CFD_FILE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "bad.csv"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        fin_cfd.read_cfd_fin(path, "cs1")


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"cg_dry": 0.8},
        {"cg_dry": 2.0, "inertia_pitch_dry": 1.0},
        {"cg_dry": 0.8, "inertia_pitch_dry": float("nan")},
        {"part": [{"name": "x", "mass": 1.0, "x": 0.5}]},
    ],
)
def test_bad_mass_input_is_refused(spec):
    with pytest.raises(ValueError):
        fin_mass.load_mass_model("cs1", DENSITY, spec)


@pytest.mark.parametrize(
    ("old", "new"),
    [("shear_modulus = 5.0e9", "shear_modulus = -5.0e9"), ("step = 0.01", "step = 0.0")],
)
def test_bad_settings_are_refused(tmp_path, old, new):
    text = fin_settings.SETTINGS_FILE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "fins.toml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        fin_settings.load_settings(path)
