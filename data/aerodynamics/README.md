# CFD aerodynamics

Only CFD results go here. Empty for now.

One CSV per rocket configuration, comma separated, with this header line:

    mach,cx
    0.05,0.55
    0.10,0.53

- `mach`: Mach number, ascending.
- `cx`: drag coefficient at zero angle of attack, referred to the rocket's reference area
  (pi/4 * largest body diameter^2).
- The table is interpolated linearly; outside its range the end values are held.

To use a file, set in `config/rockets/<rocket>.toml`:

    aero = "cfd"
    cfd_file = "<file>.csv"

(The numbers above only show the layout.)
