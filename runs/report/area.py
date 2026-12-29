"""Task 3.3 of the report: the required air brake area with the three drag models, same flights.

Run from the project folder (needs runs.uncontrolled.flight of the C'Space cases first):
    python -m runs.report.area [--cases cs1 ...] [--samples 1000] [--reuse]
--reuse takes the areas from 3_3_flights_<case>.csv instead of flying again.
Writes output/report/3_3_area.csv, 3_3_groups.csv, 3_3_flights_<case>.csv and the section 3.3 of
results.md.
"""

import argparse

from utils.flight.parallel import FEW_WORKERS
from utils.output.results import write_csv
from utils.report import area, document
from utils.report.document import fixed, markdown_table, rocket_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=document.CASES)
    parser.add_argument("--samples", type=int, default=1000, help="a multiple of 200")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()

    rows, checks, groups = [], [], []
    for case in options.cases:
        path = document.REPORT / f"3_3_flights_{case}.csv"
        known = area.read_flights(path) if options.reuse else None
        sized, flights = area.size_case(case, options.samples, options.workers, known)
        found, expected = area.check_split(case, flights)
        known = "new mass, nothing to compare with" if expected is None else f"expected {expected:.1f}"
        checks.append(f"{rocket_name(case)} {found:.1f} ({known})")
        print(f"{case}: target {sized[0]['target_m']:.1f} m, check {checks[-1]}", flush=True)
        rows += sized
        groups += area.groups(case, flights)
        if not options.reuse:
            document.REPORT.mkdir(parents=True, exist_ok=True)
            del flights["apogee_with_area_m"]
            write_csv(path, flights)

    document.write_csv_table("3_3_area", rows)
    document.write_csv_table("3_3_groups", groups)
    targets = ", ".join(f"{rocket_name(r['case'])} {r['target_m']:.1f}" for r in rows[::3])
    text = f"""
{rows[0]["flights"]} flights per rocket, the same flights for the three models, c_b = {area.C_B}, seed
{document.SEED}. The petals are fully open at once from the earliest allowed moment, so these are
minimum areas. Targets in m: {targets}.

**Area for 99 % of the flights (cm2)**

{area.table(rows, "area_p99_cm2")}

**Area for 95 % of the flights (cm2)**

{area.table(rows, "area_p95_cm2")}

**Area for the nominal flight (cm2)**

{area.table(rows, "area_nominal_cm2")}

**Flights that no area can bring to the target**

{area.table(rows, "unreachable_flights", digits=0)}

**99 % area of separate groups of {area.CHECK_FLIGHTS} flights (cm2)**

{groups_table(groups)}

Check with the first {area.CHECK_FLIGHTS} flights, split model, 99 %, in cm2: {", ".join(checks)}.

The three drag models agree within about 17 %, except the coupled one for EU1, which needs 30 cm2
instead of 38 to 39. With 200 flights the 99 % area is close to the second largest value, so it varies much
from group to group; the value of all flights is the better one. One set of petals (29.1 cm2) covers 99 %
of the flights of CS1, and of CS2b with two of the three models. Two sets (58.3 cm2) also cover CS2a,
CS2b and EU1, but not EU2.
"""
    command = f"python -m runs.report.area --samples {options.samples}"
    document.write_section("3.3", "Required area with the three drag models", text, command)
    print(text)


def groups_table(groups: list[dict]) -> str:
    return markdown_table(
        [
            {"Rocket": rocket_name(row["case"]), "Drag model": row["model"]}
            | {
                f"Group {i}": fixed(row[name])
                for i, name in enumerate((n for n in row if n.startswith("group_")), 1)
            }
            for row in groups
        ]
    )


if __name__ == "__main__":
    main()
