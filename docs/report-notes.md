### How to read this

- "All" are the 200 flights of a rocket. "Reachable" are those that the petals can bring to the target:
  above it with closed petals and below it with petals fully open from the earliest allowed moment.
  The errors of the other flights say something about the petal area and the motor, not about the law.
- E95 is the 95th percentile of |apogee - target|.
- Sensor noise, uncertainties, opening speed and temperature spread are estimates. All results of
  parts 2, 3 and 5 rest on them.

### Different from the task, and why

- **Plant A is new code for the point mass.** A controlled flight of the library takes 4 to 12 s, too long for
  the tens of thousands of flights here. `utils/flight/plant.py` flies the same equations in about 0.2 s.
  Its tests fly the library too: the apogees agree within 0.01 m, with and without control.
- **The temperature varies from flight to flight** (normal, 10 K, PROVISIONAL) in the controlled flights only.
  The uncontrolled flights and the areas stay in the ISA. The targets come from those flights.
- **The altimeter uses the pressure profile of the day** in all setups, as in the report. The rows "ISA
  altimeter" in 2.4 show what happens without it.
- **CS2b is 2.95 kg heavier** (28 December 2026), so that its uncontrolled flights stay below 3000 m: all of
  200, but 2 of 500 pass it (highest 3047 m). Its target, 0.9 x the mean, is now 2139 m instead of 3015 m.
- **The petals open less above 36.17 kPa**, on every rocket, except where a table says "no limit" and in
  the areas of 3.2 and 3.3. The limit follows the true dynamic pressure; a real controller must use its estimate.
- **One lost sensor no longer opens the petals.** The controller goes on with the other one, and the filter then
  lets the acceleration change (new in `utils/controller_airbrake/sensing.py`). Without both sensors it goes
  to `fail_safe_opening`, now 1 (open). The EuRoC rules must still be checked for this.
- **The library was not changed** and nothing was committed.

### Not done

- Row M2 (3DOF) and row D3 (CFD) of the sensitivity table: they come later, as the task says.
- 5.4: vertical gusts and a gust model near the ground. The turbulence is horizontal only and has the scale
  of medium and high altitude everywhere.
- 5.3: petals that block in the middle of the flight, and losing both sensors. The petals are
  blocked from burnout on.
- The force on a petal is its share of the drag. There is no dynamic load factor and no
  difference between the front and the rear set.

### Figures (PDF and PNG in `output/report/`)

| File | What it shows |
|---|---|
| `figure_controlled_cs1_<air brake>` | nominal flight of CS1 with noisy sensors, C1 to C3, setup M1-D2-E2-W2 |
| `figure_apogee_errors_<air brake>` | errors of the reachable flights, M1-D2-E2-W2. Box: middle half; whiskers: 5 % to 95 %; each panel has its own scale |
| `figure_required_area` | nominal flight, required area over the opening time, c_b = 1.2 |
| `figure_uncontrolled_apogees` | 500 flights per rocket |
