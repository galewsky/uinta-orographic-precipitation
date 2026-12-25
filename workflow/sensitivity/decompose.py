"""Effective precipitation perturbation, crossing demand, storm days and calibration."""

import numpy as np
import pandas as pd
from core import a
from scipy.stats import spearmanr

from paths import OUT
from paths import REVIEW as R

rows = []
for c in [9.3, 5.0]:
    f = np.load(OUT / f"posterior-{c:g}.npz")
    I = f["ix"]
    d = f["days"]
    b = f["background"]
    P = f["precipitation"]
    pw = P[:, 15:].mean(1)
    pn = P[:, :15].mean(1)
    t = 190000.0 / a.speed.to_numpy()[I]
    w = a.excess.to_numpy()[I]
    field = {
        "west_net": pw - b,
        "north_net": pn - b,
        "contrast": pw - pn,
        "W_fraction": (pw - b) / (pw - pn),
        "time_h": t / 3600.0,
        "flux": w * 2.5e6 / t,
        "cumulative": w * d * 86400.0 / t,
        "evap120": 120.0 * 86400 * d / 2.5e6,
        "demand_at7h": w * d * 24 / 7,
        "P_snowday_diff": (pw - pn) / d,
        "Pw": pw,
        "Pn": pn,
        "B": b,
    }
    for k, v in field.items():
        lo, md, hi = np.percentile(v, [5, 50, 95])
        rows.append(
            dict(
                c=c,
                diagnostic=k,
                p05=lo,
                median=md,
                p95=hi,
                pos=np.mean(v > 0),
                rhoD=spearmanr(v, d).statistic,
            )
        )
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(R / "decompose.csv", index=False)
