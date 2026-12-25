import numpy as np
import pandas as pd
from benchmark import center, linmodels
from core import balance, cat, delta, med, model, nhead, ntoe, obs, pair, rmse, solve, thar, west
from scipy.optimize import brentq

from paths import REVIEW as R
from paths import B
from refit import thar as nobs
from refit import weber

u = pd.read_csv(B / "uniform-precipitation-western-v1/inputs/oviatt-table-transcription.csv")
s = []
for n, w in (
    (0.35, 0.35),
    (0.4, 0.4),
    (0.45, 0.45),
    (0.50, 0.50),
    (0.35, 0.5),
    (0.5, 0.35),
    (0.4, 0.5),
    (0.4, 0.35),
    (0, 0),
):
    if n == 0:
        g, h = np.array(nobs), np.array(weber)
    else:
        g, h = (
            ntoe + n * (nhead - ntoe),
            u.toe_m.to_numpy() + w * (u.headwall_m - u.toe_m).to_numpy(),
        )
    sel = np.array([True] * 8 + [False] * 6) if n == 0 else u.name.isin(cat.name).to_numpy()
    assert sel.sum() == 8
    s.append(
        dict(
            n=n,
            w=w,
            matched=g[:15].mean() - h[sel].mean(),
            full=g.mean() - h.mean(),
            omitW=h[~sel].mean(),
            omitN=g[15:].mean(),
            fullW=h.mean(),
            fullN=g.mean(),
            selectedW=h[sel].mean(),
            selectedN=g[:15].mean(),
        )
    )
pd.DataFrame(s).to_csv(R / "selection.csv", index=False)
print(pd.DataFrame(s).round(2))


def uni(met):
    lp = np.linspace(0, np.log(1e5), 4001)
    E = np.vstack(
        [solve(np.tile(np.exp(p[:, None]), (1, 23)), met) for p in np.array_split(lp, 10)]
    )
    return lp, E


def fit(lp, E, y):
    loss = (((E - y) / 100) ** 2).sum(1)
    wt = np.exp(-0.5 * (loss - loss.min()))
    wt /= sum(wt)
    return np.array([med(v, wt) for v in E.T]), med(np.exp(lp), wt)


def direct(met, y):
    F = balance(y, 1.0, met) - balance(y, 0.0, met)
    return -balance(y, 0.0, met) / F


rows = []
bench = []
for c in (9.3, 5.0):
    for tm in (
        {},
        {"gamma": 4.5},
        {"gamma": 8.5},
        {"wm": 0.6},
        {"summer": 0.15},
        {"jja": 1.5},
        {"jja": -1.5},
        {"melt": 3},
    ):
        _, met = model(c, **tm)
        lp, E = uni(met)
        name = str(tm)
        cases = [(obs, 0)]
        if not tm:
            for key in ["uniform", "two", "linear", "exponential"]:
                e = linmodels(met)([], key)
                r = e - obs
                bench.append(
                    dict(
                        c=c,
                        name=key,
                        rms=rmse(r),
                        N=rmse(r[:15]),
                        W=rmse(r[15:]),
                        within=rmse(center(r)),
                        delta=delta(e),
                        pair=pair(e),
                    )
                )
            for n, w in (
                (0.35, 0.35),
                (0.4, 0.4),
                (0.45, 0.45),
                (0.5, 0.5),
                (0.35, 0.5),
                (0.5, 0.35),
            ):
                name2 = f"THAR{n}_{w}"
                y = thar(n, w)
                e, p = fit(lp, E, y)
                r = e - y
                bench.append(
                    dict(
                        c=c,
                        name=name2,
                        rms=rmse(r),
                        N=rmse(r[:15]),
                        W=rmse(r[15:]),
                        within=rmse(center(r)),
                        delta=delta(e),
                        pair=pair(e),
                    )
                )

            def equate(q):
                e, p = fit(lp, E - q / 0.0065 * west, obs)
                return delta(e) - 436

            q = brentq(equate, 1, 5)
            cases.extend((obs, x) for x in (1, 2, 3, 3.3, q))
        for y, x in cases:
            e, p = fit(lp, E - x / 0.0065 * west, y)
            m2 = model(c, dw=x, **tm)[1]
            d = direct(m2, y)
            assert rmse(e - solve(np.full(23, p), m2)) < 0.12
            rows.append(
                dict(
                    c=c,
                    scenario=name,
                    extraW=x,
                    P=p,
                    delta=delta(e),
                    rms=rmse(e - y),
                    within=rmse(center(e - y)),
                    pair=pair(e),
                    directPw=d[15:].mean(),
                    directPn=d[:15].mean(),
                    directRatio=d[15:].mean() / d[:15].mean(),
                )
            )
pd.DataFrame(rows).to_csv(R / "uniform.csv", index=False)
pd.DataFrame(bench).to_csv(R / "bench-quick.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(bench).round(3).to_string(index=False))
