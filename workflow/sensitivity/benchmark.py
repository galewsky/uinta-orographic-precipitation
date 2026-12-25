"""Point predictions, equal glacier weights. Region/longitude known at test time. No target used to set boundaries."""

import numpy as np
import pandas as pd
from core import (
    a,
    cat,
    delta,
    grids,
    med,
    model,
    obs,
    pair,
    posterior,
    readfields,
    rmse,
    runloss,
    sampl,
    solve,
    weights,
    west,
)
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from paths import REVIEW as R


def center(x):
    return np.r_[x[:15] - x[:15].mean(), x[15:] - x[15:].mean()]


def metrics(c, method, fold, e):
    r = e - obs
    h = center(r)
    return dict(
        c=c,
        method=method,
        sample=fold,
        rmse=rmse(r),
        N=rmse(r[:15]),
        W=rmse(r[15:]),
        delta=delta(e),
        pair=pair(e),
        within=rmse(h),
        withinN=rmse(h[:15]),
        withinW=rmse(h[15:]),
        R2within=1 - (h @ h) / (center(obs) @ center(obs)),
        within100=(abs(r) <= 100).sum(),
    )


def linmodels(met):
    lp = np.linspace(0, np.log(1e5), 4001)
    E = np.vstack(
        [solve(np.tile(np.exp(p[:, None]), (1, 23)), met) for p in np.array_split(lp, 10)]
    )
    pp = [PchipInterpolator(lp, E[:, k]) for k in range(23)]
    lam = cat.lon.to_numpy()
    x = (lam - lam.min()) / (lam.max() - lam.min())

    def train(omit, kind):
        ids = np.setdiff1d(np.arange(23), omit)
        if kind in ["uniform", "two"]:
            z = np.zeros(23)
            for group in [west, ~west] if kind == "two" else [np.ones(23, dtype=bool)]:
                q = ids[group[ids]]
                if not len(q):
                    return np.full(23, np.nan)
                loss = (((E[:, q] - obs[q]) / 100) ** 2).sum(1)
                wt = np.exp(-0.5 * (loss - loss.min()))
                wt /= sum(wt)
                for i in np.where(group)[0]:
                    z[i] = med(E[:, i], wt)
            return z

        def residual(ab):
            ans = (
                np.log(np.exp(ab[0]) * (1 - x) + np.exp(ab[1]) * x)
                if kind == "linear"
                else ab[0] * (1 - x) + ab[1] * x
            )
            return np.array([pp[i](ans[i]) for i in ids]) - obs[ids]

        ab = least_squares(
            residual, np.log([3000.0, 1800.0]), bounds=(0, np.log(1e5)), xtol=1.0e-11
        ).x
        return solve(
            np.exp(ab[0]) * (1 - x) + np.exp(ab[1]) * x
            if kind == "linear"
            else np.exp(ab[0] * (1 - x) + ab[1] * x),
            met,
        )

    return train


def cv(c, mat, L, nd, nb, label):
    cv, met = model(c)
    train = linmodels(met)
    D, b = grids(nd, nb)
    pred = {}
    extras = []
    blocks = [list(range(i, j)) for i, j in [(0, 6), (6, 11), (11, 15), (15, 19), (19, 23)]]
    tasks = [
        ("in", [[]]),
        ("block5", blocks),
        ("pair", [[16, 21]]),
        ("west8", [list(range(15, 23))]),
    ]
    if nd == 42:
        tasks.append(("LOO", [[i] for i in range(23)]))
    for fold, folds in tasks:
        pred[fold] = {
            k: np.full(23, np.nan) for k in ("uniform", "two", "linear", "exponential", "SB")
        }
        for omit in folds:
            key = omit if omit else np.arange(23)
            l = runloss(mat, L, weights, cv, obs, D, b, omit)
            sw = posterior(l, D, b)
            I, d, bb, P, E, v = sampl(l, D, b, sw, mat, weights, met, 16384, seed=515 + sum(omit))
            del l
            mask = np.setdiff1d(np.arange(23), omit)
            np.testing.assert_allclose(
                v, np.sum((E[:, mask] - obs[mask]) ** 2, 1) / 1e4, rtol=2.0e-6
            )
            pred[fold]["SB"][key] = np.median(E[:, key], axis=0)
            for kind in ("uniform", "two", "linear", "exponential"):
                pred[fold][kind][key] = train(omit, kind)[key]
            extras.append(
                dict(
                    c=c,
                    fold=fold,
                    hold=" ".join(map(str, cat.target_id.to_numpy()[omit])),
                    zero_share=(P[:, key] <= 0).mean(),
                    pair_p05=np.percentile(pair(E), 5),
                    pair_median=np.median(pair(E)),
                    pair_p95=np.percentile(pair(E), 95),
                    w_p05=np.percentile(rmse(E[:, 15:] - obs[15:]), 5),
                    W=np.median(a.W.to_numpy()[I]),
                )
            )
        print(c, fold, pred[fold]["SB"][key], flush=True)
    res = []
    out = cat[["target_id", "name", "lon"]].copy()
    out["observed"] = obs
    for f in pred:
        for k, e in pred[f].items():
            out[f + "_" + k] = e
            if np.isfinite(e).all():
                res.append(metrics(c, k, f, e))
    out.to_csv(R / f"predictions{label}-{c:g}.csv", index=False)
    pd.DataFrame(extras).to_csv(R / f"holdouts{label}-{c:g}.csv", index=False)
    return pd.DataFrame(res)


if __name__ == "__main__":
    mat, L = readfields()
    for nd, nb, tag in [(42, 100, ""), (84, 200, "-fine")]:
        pd.concat([cv(c, mat, L, nd, nb, tag) for c in [9.3, 5.0]]).to_csv(
            R / f"benchmarks{tag}.csv", index=False
        )
