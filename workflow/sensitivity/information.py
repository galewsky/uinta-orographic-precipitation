"""Analytic counting on exact D, B grid for positive P and matched GCM statistics."""

import numpy as np
import pandas as pd
from core import a, dprior, grids, med, model, obs, readfields, runloss, weights
from fixed import fixed

from paths import REVIEW as R
from refit import quant

D, b = grids(84, 200)
rows = []
winters = []
for tag in ["free", "unscaled"]:
    if tag == "free":
        mat, L = readfields()
        g = a
    else:
        g, mat, L = fixed("TCWV_mm")
    # All polygons have P>0 iff B/D is above the most binding polygon threshold.
    low = -np.stack([mat[:, w > 0].max(axis=1) for w in weights], axis=1).min(axis=1)
    bc = np.searchsorted(b, L[:, None] * D, side="right")
    nb = np.maximum(bc - np.searchsorted(b, low[:, None] * D, side="right"), 0)
    init = g.prior.to_numpy()[:, None] * dprior(D, a=g)
    budget = init * bc
    pos = init * nb

    def info(label, joint):
        wt = joint.sum(1)
        wt /= wt.sum()
        ok = g.rel.notna().to_numpy()
        y = dict(
            run=tag,
            stage=label,
            fraction=joint.sum() / budget.sum(),
            prior_frac=joint.sum() / (init.sum() * len(b)),
            match=wt[ok].sum(),
            above=np.average(g.exceed[ok], weights=wt[ok]),
        )
        for k in ["W", "alpha", "rel", "excess", "H", "N"]:
            x = g[k].to_numpy()
            ix = np.isfinite(x)
            y[k + "_lo"], y[k], y[k + "_hi"] = quant(x[ix], wt[ix])
        rows.append(y)

    info("budget", budget)
    info("positive", pos)
    for c in [9.3, 5.0]:
        loss = runloss(mat, L, weights, model(c)[0], obs, D, b)
        e = np.empty_like(init)
        for i in range(0, len(g), 256):
            e[i : i + 256] = np.exp(loss[i : i + 256].astype(float) * (-0.5)).sum(2)
        del loss
        info("fit" + str(c), init * e)
        for winter in sorted(g.winter_start.unique()):
            keep = (g.winter_start != winter).to_numpy()
            w = (init * e).sum(1) * keep
            winters.append(
                dict(
                    run=tag,
                    c=c,
                    dropped=winter,
                    meanlik_budget=w.sum() / budget[keep].sum(),
                    meanlik_pos=w.sum() / pos[keep].sum(),
                    W=med(g.W, w),
                    alpha=med(g.alpha, w),
                    removed_weight=1 - w.sum() / (init * e).sum(),
                )
            )
        rows[-1]["meanlik_pos"] = (init * e).sum() / pos.sum()
pd.DataFrame(rows).to_csv(R / "information.csv", index=False)
print(
    pd.DataFrame(rows)[
        ["run", "stage", "fraction", "meanlik_pos", "W", "alpha", "rel", "above", "excess"]
    ].to_string(index=False)
)

pd.DataFrame(winters).to_csv(R / "winters.csv", index=False)
