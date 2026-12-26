"""What the figures share. A Figure object writes its file and opens no window."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def save(figure: Figure, path: Path, dpi: int = 120) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)


def histogram(
    path: Path,
    values,
    lines: dict[str, float],
    title: str,
    xlabel: str,
    form: str,
    bins: int,
    height: float = 4.5,
) -> None:
    """The flights over `values`, with a named vertical line per entry of `lines`.

    form   how a line's value is written in the legend, e.g. "{:.0f} m"
    """
    values = np.asarray(values)
    figure = Figure(figsize=(8, height))
    axis = figure.subplots()
    axis.hist(values[np.isfinite(values)], bins=bins)
    for (label, value), style in zip(lines.items(), ["-", "--", ":"], strict=False):
        if np.isfinite(value):
            text = f"{label} {form.format(value)}"
            axis.axvline(value, color="black", linestyle=style, label=text)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("flights")
    axis.legend()
    save(figure, path)
