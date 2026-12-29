# To do

Saved on 27 December 2026, before the work on the report results (`simulation3_prompt.md`).
Point 4 says which of these the report work also covers.

## 1. Yaroslav

Decide:
- [ ] EuRoC motors: EU1 averages 11,163 m (target 9,000 m) and EU2 3,673 m (target 3,000 m).
- [ ] Air brake: one set of petals or two, the same for all rockets or not.
- [ ] Height limit: for the highest flight, or for 99 % of the flights.
- [ ] Control law: C1, C2 or C3.

Forward to the library session:
- [ ] Fin lift above Mach 1: 4/beta with a tip loss instead of 2/beta.
- [ ] An invalid (NaN) estimate closes the brake; the report asks for fully open.
- [ ] The vertical filter assumes the rail angle for the whole climb, so its speed is wrong in wind.

## 2. Data needed

- [ ] Fin plate: shear modulus and density.
- [ ] Weights and positions of the parts (parachute, wheel, electronics, air brakes are 1 kg each now).
- [ ] Airframe lengths: the final offsets.
- [ ] Air brake: opening speed.
- [ ] Sensors: models or noise values.
- [ ] Uncertainties: mass, thrust, drag, rail angle, wind.
- [ ] CFD drag at Mach 0.30, 0.70 and 0.85, and above Mach 1 for EU1.

## 3. Code and runs

- [ ] 2D: learn why some flights go tail-first, and whether that happens during the climb.
- [ ] 2D: run everything for every rocket, then compare with point mass.
- [ ] Fin sizing again for CS2a and CS2b (their results are from before the motor moved 12.7 mm),
      then the results table in `docs/post-processing/fin-sizing-notes.md`.
- [ ] Fin sizing for EU1 and EU2 once the plate data exist: both fail the flutter check now.
- [ ] Switch the drag to CFD when it exists.
- [ ] Remove `output/_old`, `output/_move` and the leftover `common/` in `simulation-3`, and this
      worktree once it is merged.

## 4. Overlap with the report work

- The CS2b target (0.9 x 3000 or 0.9 x 3350 m) is decided there: 0.9 x the uncontrolled mean.
- "One brake or one per rocket" becomes "one or two sets of petals". The report runs give the numbers.
- "Which control law" is answered by its comparison of C1, C2 and C3.
- The 2D runs wait: the report uses the point mass only for now.

## 5. New from the report work (27 December 2026)

Decide:
- [x] EU1: limit the opening. Still open: how strong the petals should be (results.md, 3.1).
- [x] One lost sensor: go on with the other one.
- [ ] Both sensors lost: petals open or closed. Check the EuRoC rules first.
- [ ] CS2b: where the 2.95 kg go. It decides the CG in 2D and the fin sizing.
- [ ] Burnout: acceleration as the main detection instead of the timer, at least with one set.
- [x] CS2b: extra mass, 2.95 kg.

Code:
- [ ] Horizontal speed of the prediction from a nominal flight WITH brakes: knowing the wind would
      then help instead of adding a few metres of error.
- [ ] Filter that follows the tilt of the rocket (its speed is off by up to 12 m/s).
- [ ] Turbulence in 2D, for CS2b first.
