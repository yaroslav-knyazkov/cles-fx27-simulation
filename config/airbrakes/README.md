Air brake definitions, one TOML per brake. A case uses one with `airbrake = "<name>"`, and
`--airbrake <name>` replaces it in the brake area and controller runs. `utils/case/load_case.py`
turns it into rocket-physics' `[airbrake]` table. A brake stays closed unless a control law opens
it, so uncontrolled flights do not change.

| File | What it is |
|---|---|
| `one_set.toml` | the real design: three petals, 29.14 cm2 |
| `two_sets.toml` | six petals, 58.28 cm2, wake of the first set neglected (PROVISIONAL) |
| `v1.toml`, `v2.toml` | areas chosen for the first studies, not real designs |

| Key | Meaning |
|---|---|
| `area_m2` | total petal area outside the airframe, fully open (m^2) |
| `petals` | number of petals, for the force on one of them (default 3) |
| `drag_coefficient` | c_b on that area: a number (flat plate: 1.2), or `"blunt-body"` for c_b(M) of Niskanen (2009), see `utils/flight/brake.py` |
| `max_rate` | fastest opening, full strokes per second |
| `max_extension` | largest opening used, 0 to 1 (default 1) |
| `max_dynamic_pressure` | optional, Pa: above it the petals open less, `min(1, limit / q)`. Point mass only |

The library gets a linearised drag on the rocket's reference area A: `c_b * area_m2 / A`.
A CFD table (drag over Mach and opening) is not supported yet.
