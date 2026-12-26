"""What a result rests on, said in every file and figure of the post-processing runs."""

import textwrap
from pathlib import Path


def conditions(
    *,
    cg: float | None = None,
    min_margin: float | None = None,
    source: Path | None = None,
    synthetic: bool = False,
    ceiling: float | None = None,
    base: float | None = None,
    extra: tuple[str, ...] = (),
) -> str:
    """One line without commas, for a CSV cell or a figure footer.

    `source` is the CFD points file, `base` the present rocket's apogee (to say if it is already
    above the `ceiling`), both in the units of the case (m).
    """
    parts = ["mass held constant"]
    if cg is None:
        parts.append("stability NOT checked (no CG)")
    else:
        asked = "" if min_margin is None else f" (search asks at least {min_margin:g} cal)"
        parts.append(f"static margin computed with CG {cg:g} m from the nose tip{asked}")
    if source is None:
        parts.append("drag: theory (build-up; no CFD data)")
    else:
        name = source.name.replace(",", " ")
        kind = (
            f"SYNTHETIC file {name} (NOT CFD data)"
            if synthetic
            else f"CFD file {name} (not verified here)"
        )
        parts.append(f"drag: theory corrected to {kind}")
    parts.append("base drag: coasting value also while the motor burns")
    if ceiling is not None:
        above = ""
        if base is not None and base > ceiling:
            above = f" (present rocket reaches {base:.0f} m: already above it)"
        parts.append(f"ceiling {ceiling:.0f} m above ground{above}")
    return "; ".join([*parts, *extra])


def stamp(figure, text: str) -> float:
    """Write the conditions at the foot of a matplotlib figure; returns the height it takes, as
    a share of the figure, to keep free in the layout."""
    width, height = figure.get_size_inches()
    lines = textwrap.wrap(text, int(width * 15), break_on_hyphens=False, break_long_words=False)
    figure.text(0.5, 0.005, "\n".join(lines), ha="center", va="bottom", fontsize=8)
    return 0.005 + len(lines) * 8 * 1.35 / 72 / height
