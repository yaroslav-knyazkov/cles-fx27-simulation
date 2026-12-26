"""Plot c(M) of the C'Space rockets against OpenRocket's own exports.

Run from the project folder: python -m runs.post_processing.check_drag
Writes output/check_drag/drag.png.
"""

import matplotlib

matplotlib.use("Agg")  # write the file, open no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from utils.case.load_case import load_case  # noqa: E402
from utils.paths import OUTPUT  # noqa: E402

REFERENCE = OUTPUT.parent / "tests" / "reference"
# rocket -> OpenRocket export (columns mach,cd, no header)
EXPORTS = {
    "cs1": "pro54-transition-drag.csv",
    "cs2a": "pro54-equal-drag.csv",
    "cs2b": "pro75-drag.csv",
}


def main() -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for axis, (name, file) in zip(axes, EXPORTS.items(), strict=True):
        table = load_case(name)["rocket"]["aero"]["params"]
        mach, cd = np.loadtxt(REFERENCE / file, delimiter=",", unpack=True)
        axis.plot(mach, cd, label="OpenRocket export")
        axis.plot(table["mach"], table["cx"], "--", label="ours")
        axis.set_title(name)
        axis.set_xlabel("Mach")
        axis.set_xlim(0.0, mach.max())
        axis.set_ylim(0.3, 1.0)
        axis.grid(True)
    axes[0].set_ylabel("drag coefficient")
    axes[0].legend()
    figure.tight_layout()

    folder = OUTPUT / "check_drag"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / "drag.png", dpi=120)
    print(f"wrote {folder / 'drag.png'}")


if __name__ == "__main__":
    main()
