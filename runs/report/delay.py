"""Task 2.2 of the report: the delay of the controller, with and without its compensation.

Run from the project folder:
    python -m runs.report.delay
Writes output/report/2_2_delay.csv and the section 2.2 of results.md.
"""

from utils.report import delay, document
from utils.report.document import fixed, markdown_table, rocket_name
from utils.report.flights import BRAKES

CASE, LAW = "cs1", "C3"
SHARES = [0.65, 0.83]  # of what the petals can take away


def main() -> None:
    parts, rows = [], []
    for brake in BRAKES:
        ends, found = delay.study(CASE, brake, LAW, SHARES)
        rows += [row | {k: ends[k] for k in ["closed_m", "open_m"]} for row in found]
        shown = [
            {
                "Target": f"{row['target_m']:.1f} m ({row['share_of_authority']:.0%})",
                "Rate (Hz)": f"{row['rate_hz']:.0f}",
                "Delay": row["delay"],
                "Apogee (m)": fixed(row["apogee_m"]),
                "Error (m)": fixed(row["error_m"]),
                "Petal movement (strokes)": fixed(row["petal_movement_strokes"], 2),
            }
            for row in found
        ]
        parts.append(
            f"**`{brake}`**: apogee {ends['closed_m']:.1f} m with closed petals and "
            f"{ends['open_m']:.1f} m with petals fully open from burnout.\n\n{markdown_table(shown)}"
        )
    document.write_csv_table("2_2_delay", rows)
    text = f"""
{rocket_name(CASE)}, nominal flight, ideal sensors, law {LAW}. The percentage is the share of the braking
authority that the target needs. The first three rows of each target all run at 2 Hz, because the
delay may not be longer than one period.

{(chr(10) * 2).join(parts)}
"""
    document.write_section("2.2", "Delay", text, "python -m runs.report.delay")
    print(text)


if __name__ == "__main__":
    main()
