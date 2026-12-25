"""Numerical diagnostics independent of the manuscript replay. No new observational constraints."""

import numpy as np
import pandas as pd
from core import a, delta, grids, med, model, obs, posterior, readfields, runloss, sampl, weights
from fixed import fixed

from paths import REVIEW as R


def unscaled():
    # A finer search retains all coarse grid nodes, so a success cannot be lost.
    g, mat, limit = fixed("TCWV_mm")
    rows = []
    for c in (9.3, 5.0):
        cv, met = model(c)
        for res, top in [(1, 5000), (3, 5000), (3, 8000)]:
            D, b = grids(84 * res, 200 * res, top)
            best = []
            short = []
            for i in range(0, len(g), 64):
                l = runloss(mat[i : i + 64], limit[i : i + 64], weights, cv, obs, D, b)
                best.extend(np.min(l, axis=(1, 2)))
                short.extend(np.min(l[:, D <= 70], axis=(1, 2)))
                del l
            err = 100 * np.sqrt(np.array(best) / 23)
            row = dict(
                c=c,
                scale=res,
                B_max=top,
                n_eligible=len(g),
                best=np.min(err),
                n75=(err <= 75).sum(),
                n100=(err <= 100).sum(),
                n125=(err <= 125).sum(),
                dates=g.date[err <= 100].nunique(),
                short=(np.array(short) <= 23).sum(),
            )
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(R / "grid_check.csv", index=False)


def split():
    # The two correlated integration points per profile each span the entire log-H interval.
    # Repeat inference using one point per profile to quantify integration variability.
    mat, lim = readfields()
    D, b = grids(84, 200)
    rows = []
    for c in (9.3, 5.0):
        cv, met = model(c)
        loss = runloss(mat, lim, weights, cv, obs, D, b)
        full = posterior(loss, D, b)
        for part in ["both", "r0", "r1"]:
            sw = full.copy()
            if part != "both":
                sw[~a.file.str.startswith(part).values] = 0.0
            sw /= sw.sum()
            I, d, bg, P, E, v = sampl(loss, D, b, sw, mat, weights, met)
            W = sw.sum(1)
            row = dict(
                c=c,
                points=part,
                neff=1 / (W @ W),
                W=med(a.W, W),
                alpha=med(a.alpha, W),
                rise=delta(np.median(E, axis=0)),
                rmse=np.mean((np.median(E, axis=0) - obs) ** 2) ** 0.5,
                ratio=np.median(P[:, 15:].mean(1) / P[:, :15].mean(1)),
            )
            rows.append(row)
            print(row, flush=True)
        del loss
    pd.DataFrame(rows).to_csv(R / "integration_check.csv", index=False)


if __name__ == "__main__":
    unscaled()
    split()
