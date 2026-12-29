"""Tasks 3.1 and 3.2 of the report: petals that open less at high speed, and c_b(M).

Run from the project folder, after runs.report.controller (whose flights 3.1 compares with):
    python -m runs.report.limits [--samples 1000] [--flights 200]
Writes output/report/3_1_opening_limit.csv, 3_1_controllers.csv, 3_1_petal_strength.csv, 3_2_blunt_body.csv and the sections
3.1 and 3.2 of results.md.
"""

import argparse
import math

from utils.flight.parallel import FEW_WORKERS
from utils.report import controller, document, limits
from utils.report import flights as fl
from utils.report.document import fixed, markdown_table, rocket_name

STRONGER = ["eu1", "eu2"]
STRENGTHS = [1.0, 1.25, 1.5, 2.0, 3.0, math.inf]  # times the design pressure of the petals
LIMITED = ["cs2b", "eu1", "eu2"]  # the rockets that may exceed the design pressure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000, help="flights for the areas")
    parser.add_argument("--flights", type=int, default=200, help="controlled flights")
    parser.add_argument("--workers", type=int, default=FEW_WORKERS)
    options = parser.parse_args()

    areas = []
    for case in document.CASES:
        areas += limits.size_case(case, options.samples, options.workers)[0]
        print(f"{case}: sized", flush=True)
    command = f"python -m runs.report.limits --samples {options.samples}"
    write_blunt_body(areas, command)

    controlled = []
    for case in LIMITED:
        for brake in fl.BRAKES:
            for name, limit in [("no", math.inf), ("yes", None)]:
                arguments = fl.arguments(case, brake, fl.REFERENCE)
                if limit is not None:  # None: that of the air brake
                    arguments["q_limit"] = limit
                flown = fl.fly(arguments, fl.LAWS, options.flights, options.workers)
                controlled += controller.rows(flown, fl.LAWS, case=case, airbrake=brake, limit=name)
                print(f"{case} {brake} limit {name}: flown", flush=True)
    strengths = []
    for case in STRONGER:
        for brake in fl.BRAKES:
            for factor in STRENGTHS:
                arguments = fl.arguments(case, brake, fl.SELECTED)
                arguments["q_limit"] = factor * limits.DESIGN_PRESSURE
                flown = fl.fly(arguments, ["C3"], options.flights, options.workers)
                strengths.append(limits.strength_row(case, brake, factor, flown))
            print(f"{case} {brake} strengths: flown", flush=True)
    write_limit(areas, controlled, strengths, command, options.flights)


def write_blunt_body(areas: list[dict], command: str) -> None:
    rows = [row for row in areas if row["variant"] != "limited"]
    document.write_csv_table("3_2_blunt_body", rows)
    shown = []
    for case in document.CASES:
        constant, blunt = controller.pick(rows, case=case)
        shown.append(
            {
                "Rocket": rocket_name(case),
                "Mach at opening": fixed(constant["mach_at_opening"], 2),
                "Nominal, c_b = 1.2 (cm2)": fixed(constant["area_nominal_cm2"]),
                "Nominal, c_b(M) (cm2)": fixed(blunt["area_nominal_cm2"]),
                "99 %, c_b = 1.2 (cm2)": fixed(constant["area_p99_cm2"]),
                "99 %, c_b(M) (cm2)": fixed(blunt["area_p99_cm2"]),
            }
        )
    text = f"""
{markdown_table(shown)}

{rows[0]["flights"]} flights per rocket, split drag model, seed {document.SEED}, c_b(M) of Niskanen (2009),
eq. B.1, B.2 and 3.94. c_b(M) is below 1.2 up to about Mach 0.80 and above it for faster flight, so
the slow rockets need more area and a rocket that opens supersonic needs less.
"""
    document.write_section("3.2", "Petal drag that depends on the Mach number", text, command)


def write_limit(areas, controlled, strengths, command: str, flights: int) -> None:
    rows = [r for r in areas if r["variant"] != "blunt_body" and r["case"] in LIMITED]
    document.write_csv_table("3_1_opening_limit", rows)
    document.write_csv_table("3_1_controllers", controlled)
    document.write_csv_table("3_1_petal_strength", strengths)
    stronger = markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Air brake": row["airbrake"],
                "Petal holds (N)": "no limit" if row["factor"] == math.inf else fixed(row["petal_holds_n"]),
                "Largest force (N)": fixed(row["largest_petal_force_n"]),
                "Flights that can reach the target": f"{row['reachable_flights']} of {row['flights']}",
                "E95, all (m)": fixed(row["e95_m"]),
                "E95, reachable (m)": fixed(row["reachable_e95_m"]),
            }
            for row in strengths
        ]
    )
    sizes = markdown_table(
        [
            {
                "Rocket": rocket_name(row["case"]),
                "Limit": "yes" if row["variant"] == "limited" else "no",
                "Nominal area (cm2)": fixed(row["area_nominal_cm2"]),
                "99 % area (cm2)": fixed(row["area_p99_cm2"]),
                "Flights no area can help": row["unreachable_flights"],
            }
            for row in rows
        ]
    )
    labels = {"case": "Rocket", "airbrake": "Air brake", "limit": "Limit", "law": "Law"}
    shown = {
        "mean_error_m": ("Mean error (m)", 1),
        "e95_m": ("E95 (m)", 1),
        "largest_petal_force_n": ("Largest force on a petal (N)", 1),
    }
    design = limits.DESIGN_PRESSURE * limits.C_B * 971.29e-6
    text = f"""
Limit: delta_max = min(1, q_limit / q) with q_limit = {limits.DESIGN_PRESSURE / 1000:.2f} kPa. It acts on the
petals of plant A and the prediction knows it. The force on one petal is the drag of the brake divided
by the number of petals; at the design pressure it is {design:.1f} N.

**Required area** ({rows[0]["flights"]} flights, split drag model, c_b = {limits.C_B})

{sizes}

**Controllers** ({flights} flights, all of them, setup M1-D2-E2-W2)

{controller.table(controller.pick(controlled, flights="all"), shown, labels)}

**Stronger petals with the matching limit** ({flights} flights, law C3, setup M1-D2-E1-W1)

{stronger}
"""
    document.write_section("3.1", "Opening limit at high speed", text, command)


if __name__ == "__main__":
    main()
