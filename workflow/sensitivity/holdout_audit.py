"""Check zero snowfall in each held-out glacier. Isolate an obsolete South Fork sensitivity."""

import numpy as np
import pandas as pd
from core import cat, grids, model, obs, posterior, readfields, runloss, sampl, weights

from paths import REVIEW as R
from paths import B


def run():
    mat, L = readfields()
    D, b = grids()
    aar = pd.read_csv(B / "glaciers.csv").AAR.to_numpy(dtype=float)
    old = aar.copy()
    # Exploratory 2016 assignment. Excluded from every manuscript result.
    old[18] = 2610.0
    rows = []
    for c in (9.3, 5.0):
        cv, met = model(c)
        for which, y in [("THAR", obs), ("AAR", aar), ("retired", old)]:
            if which == "retired" and c != 9.3:
                continue
            for i, j in [(0, 6), (6, 11), (11, 15), (15, 19), (19, 23), (16, 22)]:
                pair = (i, j) == (16, 22)
                if which == "retired" and i != 0:
                    continue
                omit = [16, 21] if pair else list(range(i, j))
                loss = runloss(mat, L, weights, cv, y, D, b, omit)
                sw = posterior(loss, D, b)
                I, d, bb, P, E, v = sampl(
                    loss, D, b, sw, mat, weights, met, 16384, seed=515 + sum(omit)
                )
                del loss
                for k in omit:
                    valid = P[:, k] > 0
                    assert np.array_equal(valid, np.isfinite(E[:, k]))
                    rows.append(
                        dict(
                            targets=which,
                            c=c,
                            fold="pair" if pair else "block5",
                            id=cat.target_id.iat[k],
                            n=len(valid),
                            dry=(~valid).sum(),
                        )
                    )
    data = pd.DataFrame(rows)
    data.to_csv(R / "holdout_audit.csv", index=False)
    print(data.groupby(["targets", "c"])[["n", "dry"]].sum())
    assert data.query('targets!="retired"').dry.sum() == 0


if __name__ == "__main__":
    run()
