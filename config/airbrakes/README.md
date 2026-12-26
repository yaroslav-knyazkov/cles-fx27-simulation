Air brake definitions, one TOML per brake. A case uses one with `airbrake = "<name>"`;
`utils/case/load_case.py` turns it into rocket-physics' `[airbrake]` table. A brake stays closed
unless a control law opens it, so uncontrolled flights do not change.

| Key | Meaning |
|---|---|
| `area_m2` | total petal area outside the airframe, fully open (m^2) |
| `drag_coefficient` | c_b on that area (flat plate: 1.2) |
| `max_rate` | fastest opening, full strokes per second |
| `max_extension` | largest opening used, 0 to 1 (default 1) |

The library gets a linearised drag on the rocket's reference area A: `c_b * area_m2 / A`.
A CFD table (drag over Mach and opening) is not supported yet.
