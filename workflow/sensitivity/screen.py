"""Table S3. Refit stricter inflow screens on the original, paired H samples."""

import numpy as np
import pandas as pd
from core import a, delta, grids, model, obs, posterior, readfields, runloss, solve, weights
from scipy.sparse import csr_matrix

from paths import REVIEW as R
from refit import quant
from states import reference


def screens():
    g = reference()
    sector = g.direction_from_deg.between(225, 315)
    flow = g.eastward_vapor_transport.clip(lower=0) * np.cos(np.radians(g.lat))
    assert sector.sum() == 10274
    assert round(100 * flow[g.humid_inflow].sum() / flow[sector].sum(), 1) == 88.7
    for name, rh, u, lo, hi in [
        ("base", 0.65, 2, 225, 315),
        ("RH75", 0.75, 2, 225, 315),
        ("RH80", 0.80, 2, 225, 315),
        ("U4", 0.65, 4, 225, 315),
        ("sector", 0.65, 2, 240, 300),
    ]:

        def select(z):
            return z.direction_from_deg.between(lo, hi) & (z.RH_water >= rh) & (z.u >= u)

        sel = g[select(g)]
        area = np.cos(np.deg2rad(sel.lat))
        denom = np.cos(np.deg2rad(g.drop_duplicates(["lat", "lon"]).lat)).sum()
        total = area.groupby(sel.winter_start).sum()
        q = a.copy()
        q["days"] = q.winter_start.map(total) / denom
        q["prior"] = q.prior * q.area / (10 * q.winter_start.map(total) * q.weight) * select(q)
        yield name, sel, total.mean() / denom, q


def matched(sel, q):
    """Reference values are diagnostics. They do not enter the likelihood."""
    cols = []
    temp = sel.T_lowest_C.to_numpy()
    cos = np.cos(np.deg2rad(sel.lat.to_numpy()))
    winter = sel.winter_start.to_numpy()
    water = sel.TCWV_mm.to_numpy()
    for t in q.T_lowest_C.unique():
        mask = (temp >= t - 2.5) & (temp < t + 2.5)
        if mask.sum() >= 20 and np.unique(winter[mask]).size >= 3:
            cols.append((t, *quant(water[mask], cos[mask])[1:]))
    return pd.DataFrame(cols, columns=["T", "median", "p95"]).set_index("T").reindex(q.T_lowest_C)


def draw(c, loss, sw, q, mat, D, b, met):
    # Reproduce the main sampler, including its different offsets for the two fits.
    rng = np.random.default_rng(12162026)
    n = 8192
    w = sw.sum(1)
    ii = np.searchsorted(w.cumsum(), (np.arange(n) + rng.random(None if c == 9.3 else n)) / n)
    grid = q.iloc[ii].reset_index(drop=True)
    P = np.empty((n, 23))
    W = csr_matrix(weights)
    for _, part in grid.groupby("file"):
        for _, sub in part.groupby("position"):
            ids = sub.index.to_numpy()
            i = ii[ids[0]]
            pdf = (
                np.exp(
                    -0.5 * loss[i].astype(float)
                    - 0.5 * (np.log(D / q.days.iat[i])[:, None] / 0.35) ** 2
                )
                / D[:, None]
            )
            cp = pdf.ravel().cumsum()
            j, k = np.unravel_index(np.searchsorted(cp, rng.random(len(ids)) * cp[-1]), pdf.shape)
            P[ids] = (W @ np.maximum(mat[i] * D[j, None] + b[k, None], 0).T).T
    E = np.vstack([solve(x, met) for x in np.array_split(P, 16)])
    return delta(np.median(E, axis=0)), np.median(P[:, 15:].mean(1) / P[:, :15].mean(1))


def run():
    mat, L = readfields()
    D, b = grids(84, 200)
    rows = []
    subsets = [(k, sel, d, q, matched(sel, q)) for k, sel, d, q in screens()]
    for c in (9.3, 5.0):
        cv, met = model(c)
        loss = runloss(mat, L, weights, cv, obs, D, b)
        for name, sel, days, q, match in subsets:
            sw = posterior(loss, D, b, a=q)
            rise, ratio = draw(c, loss, sw, q, mat, D, b, met)
            mask = match["median"].notna().values
            w = sw.sum(1)
            W = quant(q.W.to_numpy()[mask], w[mask])[1]
            row = dict(
                case=name,
                c=c,
                profiles=len(sel),
                days=days,
                rise=rise,
                ratio=ratio,
                W=W,
                matched=w[mask].sum(),
            )
            print(row, flush=True)
            rows.append(row)
        del loss
    pd.DataFrame(rows).to_csv(R / "inflow.csv", index=False)


if __name__ == "__main__":
    run()
