# Filling in a structure file

The loads calculation needs one file that describes your rocket: `config/structure/<name>.toml`.
Copy `example.toml`, rename it, and replace **every** number. The values in the example are
placeholders, not FX27 data.

Run it from the `simulation-3` folder:

    python -m runs.post_processing.loads cs1 --structure <name> [--gust 10]

If something in the file is wrong, the run stops and names the file, the item and the key.

## Units and positions

- Lengths and positions in **m**, masses in **kg**, forces and weights in **N**, speeds in **m/s**.
- **Weights are forces.** A part of 0.5 kg is `weight = 4.9` (mass times `gravity`).
- Positions are measured **from the nose tip towards the tail**.
  - A key called `x` in a table that has a `section` is measured from the **top (nose end) of that
    section**.
  - `rest_x` and `carry_x` are measured from the **nose tip**.
- Sections are listed **in order from nose to tail**.

## Top of the file

| key | meaning |
|---|---|
| `gravity` | m/s^2, used to turn weights into masses (9.81) |
| `slices` | whole number, 1 or more: pieces each section and the motor are cut into (40 is fine) |

All keys below are needed unless marked **optional**. No other keys are allowed.

## `[[section]]` - one per tube, nose first

| key | meaning |
|---|---|
| `name` | your name for it; must be different for every section |
| `length` | m, along the axis |
| `diameter` | m, mean outer diameter. The **first** section's diameter is the reference for the aerodynamics |
| `wall` | m, wall thickness |
| `weight` | N, the section's own structure only (not the things mounted in it) |

## `[[joint]]` - one between each pair of neighbouring sections, in order

| key | meaning |
|---|---|
| `name` | for the reports |
| `tag` | short, different for every joint; used in CSV column names |
| `screws` | `1` = a latch; `3` or more = screws on a circle. `2` is refused (it cannot carry a moment) |
| `bolt_circle` | m, **diameter** of the screw circle. Needed for screws, not allowed for a latch |
| `screw_allowable` | **optional**, N. Screws: the load **one** screw may carry. Latch: the pull (tension) it holds |

Without `screw_allowable` the joint is reported as **NOT CHECKED**. A latch is only ever checked in
tension, not in shear or bending.

The screw load assumes that the screws carry all the axial force and the whole moment (tension
and compression, no help from tubes bearing on each other), and share the shear equally. Give an
allowable that fits how your screw is really loaded in your material.

## `[[mass]]` - **optional**, anything heavy mounted inside

| key | meaning |
|---|---|
| `name` | for messages (do not call it "Motor": the motor has its own table) |
| `section` | name of the section it is in |
| `x` | m from the top of that section to its centre of gravity (inside the section) |
| `weight` | N |

## `[motor]`

| key | meaning |
|---|---|
| `section` | section that holds the motor |
| `aft_offset` | m, how far the aft end of the motor is **forward** of the section's aft end |
| `thrust_at` | `"aft"` (retainer) or `"fwd"` (thrust plate): where thrust pushes the airframe |
| `diameter`, `length` | m. The motor must fit inside the section |
| `loaded_mass` | kg, full motor with casing |
| `propellant_mass` | kg, less than `loaded_mass` |
| `model`, `average_thrust`, `peak_thrust`, `burn_time` | **optional**, for your own record |

Thrust comes from the simulated flight, not from this table. Use the motor that is flown: the
run lists the differences.

## `[fins]`

| key | meaning |
|---|---|
| `section` | section the fins are on |
| `x` | m from the top of that section: the fins' centre of gravity **and** centre of pressure |
| `count` | number of fins |
| `weight` | N, all fins together |
| `root_chord`, `tip_chord` | m |
| `span` | m, one fin, from the body surface to the tip |
| `sweep` | m along the axis, from the root leading edge to the tip leading edge (positive = swept back) |

## `[aero]`

| key | meaning |
|---|---|
| `nose_cp_fraction` | nose centre of pressure divided by nose length (ogive 0.466, cone 0.667) |
| `nose_drag_x` | m from the nose tip, where the nose drag acts (inside the first section) |
| `cd_nose`, `cd_body`, `cd_fins`, `cd_base` | drag coefficients, on the first section's area; their sum is the rocket's Cd. `cd_base` applies with the motor off |
| `body_lift` | body-lift constant (about 1.1) |

## `[brake]`

Required even without an airbrake: set `area = 0`.

| key | meaning |
|---|---|
| `section`, `x` | where the flap force acts (not on the very end of the section) |
| `area` | m^2, all flaps fully open |
| `cd` | flap drag coefficient |
| `flaps` | number of flaps |
| `cp_radius` | m from the rocket axis to one flap's centre of pressure |

## `[anchor]` - shock-cord attachment

| key | meaning |
|---|---|
| `section` | any section except the first (the first one separates) |
| `x` | m from the top of that section |

## `[[parachute]]` - drogue first, then main

| key | meaning |
|---|---|
| `name` | for the reports |
| `diameter` | m, canopy |
| `cd` | canopy drag coefficient |
| `opening_factor` | opening-shock factor Cx (about 1.6) |
| `worst_speed` | m/s, the worst speed it could open at. **This often sets the design loads**, so choose it with care |

## `[ground]`

| key | meaning |
|---|---|
| `rest_x` | m from the nose tip: where it stands on the ground |
| `carry_x` | two different positions, m from the nose tip: where it is held when carried |

## Signs in the results

- **N** axial force: positive = tension, negative = compression.
- **V** shear: sum of the sideways forces on the part nose-side of the cut.
- **M** bending moment from those forces about the cut.

The sideways direction is the one the assumed gust pushes; a gust from the other side gives the
same sizes with V and M reversed.

## The launch rail

While the rocket is on the rail, only the axial force **N** is computed. The sideways forces the
rail puts into the rocket (through the rail buttons) are **not modelled**, so V and M are zero
there and screw loads and stresses follow from N alone. A worst case found on the rail is marked
`ON THE RAIL` (`on_the_rail` in `section_stress.csv`). Check the rail-button loads separately.

## What the results are not

Preliminary design only: subsonic (Mach up to 0.8), quasi-static (no vibration or gust
overshoot), angle of attack assumed from a gust, parachute opening force on the high side, no
buckling or hole stresses. The "hand-typed case" column is a comparison, not an upper limit.
