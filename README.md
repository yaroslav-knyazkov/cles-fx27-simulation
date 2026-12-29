# simulation-3

Flight simulations of the FX27 rockets for C'Space and EuRoC: uncontrolled flight, ideal mass and
drag, motor sweep, air brake size and air brake controller. The physics comes from the
`rocket-physics` library.

Run everything from this folder, for example:

```
.venv/Scripts/python -m runs.uncontrolled.flight cs1
.venv/Scripts/python -m runs.uncontrolled.flight cs1 --model planar
```

`--help` after any run lists its options.

## Folders

| Folder | What is in it |
|---|---|
| `config/` | What you edit: every rocket, motor, site, weather, air brake and controller |
| `data/` | Thrust curves and CFD aerodynamics |
| `runs/uncontrolled/` | Flight without a brake, ideal mass, ideal drag, EuRoC motor sweep |
| `runs/controller_airbrake/` | Brake area, controller, tuning of C2 |
| `runs/post_processing/` | Component drag, CFD curves, design search, fins, loads, point mass against 2D |
| `runs/report/` | The tables and figures of the air brake report, see below |
| `utils/` | The code behind the runs, see below |
| `tests/` | `.venv/Scripts/python -m pytest` |
| `output/` | Results. Not in git, everything in it can be made again |

A run shows only the steps of its algorithm. The rest is in `utils/`:

| Folder | What is in it |
|---|---|
| `utils/case/` | Turns the files of `config/` into a rocket to fly: drag, lift, CG and inertia, uncertainties, target |
| `utils/flight/` | Flying: Monte Carlo, 2D, coast to apogee, when the brake may open, parallel workers |
| `utils/output/` | Result folders, CSV files, plots, command line options |
| `utils/uncontrolled/`, `utils/controller_airbrake/`, `utils/post_processing/`, `utils/report/` | The code of one group of runs. In `post_processing` the first word of a file says which run: `fin_`, `load_`, `cfd_`, `design_` |

## Rockets (`config/cases/`)

| Case | Competition | Limit or target | State |
|---|---|---|---|
| `cs1` | C'Space, decreasing transition, pro54 | below 3000 m | motor chosen |
| `cs2a` | C'Space, equal diameter, pro54 | below 3000 m | motor chosen |
| `cs2b` | C'Space, equal diameter, pro75 | below 3000 m | motor chosen |
| `eu1` | EuRoC, pro98 17907N2540 | 9000 m | provisional motor |
| `eu1b` | EuRoC, pro98 15227N2501 | 9000 m | alternative to `eu1` |
| `eu2` | EuRoC, pro75 3618L995 | 3000 m | provisional motor |

A case names a rocket, a motor, a site, a weather, an air brake and a controller. To change a
rocket, edit `config/rockets/<name>.toml`.

## Models

| `--model` | What it is |
|---|---|
| `point` | Point mass. Turns into the wind at once. Fast |
| `planar` | 2D: the rocket pitches, has an angle of attack and turns into the wind with a delay. Only the wind in the plane of the rail counts. About 5 times slower |

The CG and inertia for 2D and for fin sizing come from `config/mass_layout.toml` (the parts in the
OpenRocket files). The fins end at the end of the motor tube, the nozzle is 12.7 mm behind it.

## Simulations, in this order

| Run | Answers | Needs first |
|---|---|---|
| `runs.uncontrolled.flight <case>` | How high does it fly, and how much does that vary? | |
| `runs.uncontrolled.ideal_mass <case>` | Which airframe mass keeps it below the limit? | in 2D: `uncontrolled` in 2D and the point-mass answer |
| `runs.uncontrolled.ideal_drag <case>` | Which drag keeps it below the limit? | same |
| `runs.uncontrolled.motor_sweep` | Which EuRoC motor reaches which height? | |
| `runs.controller_airbrake.brake_area <case>` | How large must the air brake be? | `uncontrolled` |
| `runs.controller_airbrake.controller <case> --monte-carlo` | How close to the target do C1, C2 and C3 end? | `uncontrolled` |
| `runs.controller_airbrake.tune_c2 <cases>` | Which gains suit C2? (not in `everything`) | `uncontrolled` |
| `runs.everything --model <model>` | All of the above for every rocket | |
| `runs.post_processing.compare_models` | What changes from point mass to 2D? | results of both |

The runs about loads, fins, component drag, CFD curves and design search are described in
`docs/post-processing/`.

## Controller setups

A controlled point-mass flight is flown by `utils/flight/plant.py`: the library's equations in fast
code, checked against the library by `tests/flight/test_plant.py`. The options of the prediction
(command line, or `config/controllers/`) are in the setup name, e.g. `M1-D2-E1-W1`:

| Option | Values |
|---|---|
| `--airbrake` | `one_set`, `two_sets` (`config/airbrakes/`) |
| `--drag` | `linearised` D1, `split` D2 |
| `--atmosphere` | `isa` E1, `flight` E2: the real one of that flight |
| `--wind` | `zero` W1, `flight` W2: the real one of that flight |

E2 and W2 know the weather perfectly, so they show the best case.

## Air brake report

`output/report/results.md` has one section per task, with the command that made it. The runs, in
this order: `runs.report.area`, `delay`, `tuning` (after `tune_c2` with both air brakes),
`controller`, `limits`, `cs2b`, `detection`, `faults`, `figures`. The text at the top of the file is
`docs/report-notes.md`.

## Results

```
output/<case>/<model>/uncontrolled/     summary.csv, samples.csv, apogee.png
output/<case>/<model>/ideal_mass/       result.csv (highest flight), result_p99.csv
output/<case>/<model>/ideal_drag/       the same
output/<case>/<model>/brake_area/       table.csv, summary.csv, area_over_time.png, ...
output/<case>/<model>/controller/       <sensors>_<air brake>_<setup>/table14.csv, flight_C1.png, ...
output/report/                          the air brake report: results.md, CSV tables, figures
output/motor_sweep/<model>/             sweep.csv, sweep.png
output/comparison/                      point mass against 2D
output/logs/<model>/                    what each step of runs.everything printed
```

## Provisional values

| Value | File |
|---|---|
| Uncertainties: mass, thrust, drag, rail angle, wind, temperature | `config/uncertainties.toml` |
| Strength of the turbulence | `config/weather/gusts.toml` |
| Air brake area, drag coefficient, speed | `config/airbrakes/` |
| Sensor noise | `config/controllers/default.toml` |
| Airframe length equations | `config/airframe.toml` |
| The four 1 kg components (parachute, wheel, electronics, air brakes) | `config/mass_layout.toml` |
| Lift above Mach 1: corrected here until the library is | `utils/case/normal_force.py` |
