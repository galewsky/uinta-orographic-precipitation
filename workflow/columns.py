"""Verify every weighted comparison in Figure 4 from the 12-cell profile sample."""

from functools import lru_cache

import numpy as np
import pandas as pd

from invert import prior
from paths import Q, S
from states import reference

g = reference().query("humid_inflow")
T = g.T_lowest_C.to_numpy()
winter = g.winter_start.to_numpy()
w = np.cos(np.deg2rad(g.lat.to_numpy()))
water = g.TCWV_mm.to_numpy()


@lru_cache(None)
def matched(t):
    i = (T >= t - 2.5) & (T < t + 2.5)
    if i.sum() < 20 or len(np.unique(winter[i])) < 3:
        return np.full(2, np.nan)
    y = water[i]
    a = w[i]
    o = np.argsort(y)
    return np.interp([0.5, 0.95], (a[o].cumsum() - 0.5 * a[o]) / a.sum(), y[o])


a = prior()
ref = np.array([matched(t) for t in a.T_lowest_C])
table = np.column_stack([a.T_lowest_C, a.TCWV_mm * a.alpha, ref])
np.testing.assert_allclose(table, pd.read_csv(Q / "columns.csv.gz"), rtol=1.0e-8, atol=1.0e-9)
grid = np.load(S / "gcm-threshold-grid.npz")
np.testing.assert_allclose(
    [matched(x) for x in grid["T_C"]], grid["thresholds"][:, :2], atol=1.0e-7
)
print(
    "Verified all",
    len(a),
    "atmospheric states and",
    len(grid["T_C"]),
    "Figure 4 reference temperatures",
)
