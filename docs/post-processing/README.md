# Post-processing prototypes: status, 26 Dec 2026

Prototypes that later move into rocket-physics as add-ins. The plan is in
`rocket-physics/dev/docs/backlog.md`, section "Post-processing add-ins".

| Plan step | Run | State |
|---|---|---|
| 1. Apogee sensitivity | in the library: `plot_sensitivity(study)` | in main |
| 2. Component drag | `python -m runs.post_processing.component_drag cs1` | built, QA accepted |
| 3. CFD curves | `python -m runs.post_processing.cfd_curves cs1` | built, QA defects fixed; no real CFD data yet |
| 4. Design search | `python -m runs.post_processing.design_search cs1` | built, QA defects fixed; mass held constant |
| 5. Structural loads | `python -m runs.post_processing.loads cs1 --structure example` | built, equal to the MATLAB script, QA defects fixed |
| 6. Fin sizing | `python -m runs.post_processing.fin_sizing cs1` | built, QA defects fixed; example masses; flutter formula not checked against its source |

The fixes made after the QA reports are covered by tests, but QA has not checked them again.

## Corrections to the notes in this folder

- CFD Mach numbers: `cfd-design-notes.md` says 0.3 / 0.75 / 0.85. That was replaced after QA by
  0.30 / 0.70 / 0.85 (4 points: 0.25 / 0.55 / 0.65 / 0.85; 5 points: 0.35 / 0.60 / 0.70 / 0.85 /
  0.90). They were chosen on invented drag curves: they rank the choices and do not predict the CFD
  error.

## Needed to go further

- Real part masses and positions of each rocket. There are two example lists for now, to be made one:
  `config/mass/<case>.toml` (fin sizing) and `config/mass_layout.toml` (the other runs).
- The shear modulus of the fin plate, and the original of NACA TN 4197 to check the flutter formula.
- A structure file for the real rocket: see `config/structure/README.md`.
- CFD points: format as in `data/aerodynamics/cfd_points_example_SYNTHETIC.csv`.
- Confirmation of the limits in `config/design/bounds.toml`.

## Known limits

- Base drag is the coasting value, also while the motor burns.
- The gain from a longer tail cone comes from one empirical formula in the drag model. Check with CFD.
- The library uses a cone's area for the haack nose, so total drag is about 2 % low (QA).
- Shear and bending use an assumed gust angle. There is no angle of attack before 3DOF.
- The largest structural loads come from the main parachute at a typed 35 m/s, not a simulated speed.
