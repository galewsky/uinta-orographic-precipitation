"""Recompute the four simple model comparisons in Table S6 for both ELA reconstructions."""

import benchmark as be
import numpy as np
import pandas as pd
from core import model, obs
from reconstruct import simplegradient

from paths import REVIEW as R

out = []
for name, y in [("AAR", pd.read_csv(R / "crosswalk.csv").AAR.to_numpy()), ("THAR", obs)]:
    be.obs = y
    for c in (9.3, 5.0):
        met = model(c)[1]
        train = be.linmodels(met)
        for method in ["one", "two", "linear", "Wgradient"]:
            for typ, folds in [
                ("all", [[]]),
                (
                    "block5",
                    [list(range(i, j)) for i, j in [(0, 6), (6, 11), (11, 15), (15, 19), (19, 23)]],
                ),
            ]:
                e = np.zeros(23)
                for omit in folds:
                    key = omit if omit else np.arange(23)
                    v = (
                        simplegradient(omit, met, y, train)
                        if method == "Wgradient"
                        else train(omit, {"one": "uniform"}.get(method, method))
                    )
                    e[key] = v[key]
                out.append(dict(source=name, **be.metrics(c, method, typ, e)))
pd.DataFrame(out).to_csv(R / "gradient.csv", index=False)
