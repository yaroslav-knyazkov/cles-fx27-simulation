"""Task 4 of the report: other motors and extra mass, to bring CS2b below the 3000 m limit.

Run from the project folder:
    python -m runs.report.cs2b [--samples 200]
Writes output/report/4_motors.csv, 4_extra_mass.csv and the section 4 of results.md.
"""

import argparse

from utils.case.load_case import read_toml
from utils.flight.parallel import FEW_WORKERS
from utils.report import cs2b, document
from utils.report.document import fixed, markdown_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()
    limit = read_toml("cases", cs2b.CASE)["max_apogee"]

    masses = cs2b.extra_mass_rows(options.samples, limit, options.workers)
    document.write_csv_table("4_extra_mass", masses)
    motors = []
    for name in cs2b.motors():
        motors.append(cs2b.motor_row(name, options.samples, limit))
        print(f"{name}: {motors[-1]['mean_apogee_m']:.0f} m", flush=True)
    document.write_csv_table("4_motors", motors)

    motor_table = [
        {
            "Motor": row["motor"],
            "Grains": row["grains"],
            "Airframe": row["airframe"],
            "Length (m)": fixed(row["length_m"], 3),
            "Airframe mass (kg)": fixed(row["airframe_mass_kg"], 3),
            "Mean apogee (m)": fixed(row["mean_apogee_m"]),
            "Std (m)": fixed(row["std_m"]),
            f"Above {limit:.0f} m": f"{row['share_above_limit']:.1%}",
            "Rail exit, mean / lowest (m/s)": f"{row['rail_exit_mean_m_s']:.1f} / "
            f"{row['rail_exit_lowest_m_s']:.1f}",
        }
        for row in motors
    ]
    mass_table = [
        {
            "Goal": row["goal"],
            "Extra mass (kg)": fixed(row["extra_mass_kg"], 2),
            "Mean apogee (m)": fixed(row["mean_apogee_m"]),
            "Std (m)": fixed(row["std_m"]),
            f"Above {limit:.0f} m": f"{row['share_above_limit']:.1%}",
            "Rail exit, mean / lowest (m/s)": f"{row['rail_exit_mean_m_s']:.1f} / "
            f"{row['rail_exit_lowest_m_s']:.1f}",
        }
        for row in masses
    ]
    text = f"""
{options.samples} uncontrolled flights per row, seed {document.SEED}, ISA. Yaroslav chose the last row of the second
table (28 December 2026): `config/rockets/cs2b.toml` now has 2.95 kg more. Here "present" is the rocket without it.

**Other Pro75 motors.** First row: the present motor. "kept": length and airframe mass are those of
CS2b, the motor is not longer than the present one. "longer tube": the motor does not fit the present
tube, so the tube is longer by the difference of the motor cases (`config/airframe.toml`) and the
airframe mass is that of `config/airframe_masses.toml`.

{markdown_table(motor_table)}

**Present motor with extra mass**, added to the airframe without changing its length or its drag.

{markdown_table(mass_table)}
"""
    command = f"python -m runs.report.cs2b --samples {options.samples}"
    document.write_section("4", "Uncontrolled flight of CS2b", text, command)
    print(text)


if __name__ == "__main__":
    main()
