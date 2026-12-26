"""Our c(M) stays close to OpenRocket's own exports."""

import numpy as np
import pytest

from runs.post_processing.check_drag import EXPORTS, REFERENCE
from utils.case.load_case import load_case


@pytest.mark.parametrize("name", EXPORTS)
def test_drag_within_4_percent_of_openrocket(name):
    table = load_case(name)["rocket"]["aero"]["params"]
    mach, cd = np.loadtxt(REFERENCE / EXPORTS[name], delimiter=",", unpack=True)
    part = (mach >= 0.1) & (mach <= 1.3)
    ours = np.interp(mach[part], table["mach"], table["cx"])
    np.testing.assert_allclose(ours, cd[part], rtol=0.04)
