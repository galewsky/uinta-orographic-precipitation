"""AAR and THAR fits. Only AAR is used for the alternative reconstruction in the paper."""

import benchmark as be
import numpy as np
import pandas as pd
from core import (
    assess,
    cat,
    delta,
    grids,
    head,
    model,
    obs,
    pair,
    posterior,
    readfields,
    runloss,
    sampl,
    solve,
    toe,
    weights,
    west,
)
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from paths import REVIEW as R
from paths import B

AN = [3100, 3160, 3060, 3140, 3170, 3130, 3210, 3125, 3210, 3230, 3130, 3045, 3110, 3020, 2990]
AW = [2621, 2682, 2524, 2774, 2646, 2743, 2725, 2728]
x = (cat.lon.to_numpy() - cat.lon.to_numpy()[15:].mean()) / 0.1


def simplegradient(omit, met, y, train):
    ids = np.setdiff1d(np.arange(15, 23), omit)
    lp = np.linspace(0, np.log(1e5), 501)
    E = solve(np.tile(np.exp(lp[:, None]), (1, 23)), met)
    pp = [PchipInterpolator(lp, E[:, k]) for k in range(23)]

    def residual(ab):
        return np.array([pp[i](ab[0] + ab[1] * x[i]) for i in ids]) - y[ids]

    ab = least_squares(residual, np.log([3000.0, 0.7]), xtol=1.0e-11).x
    e = train(omit, "two")
    e[west] = solve(np.exp(ab[0] + ab[1] * np.where(west, x, 0.0)), met)[west]
    return e


if __name__ == "__main__":
    sites = pd.read_csv(B / "glaciers.csv")
    np.testing.assert_array_equal(cat.target_id, sites.target_id)
    AAR = sites.AAR.to_numpy(dtype=float)
    np.testing.assert_array_equal(AAR, np.r_[AN, AW])
    assert sites.Laabs2011.is_unique and sites.Laabs2011[18] == 179
    pd.DataFrame(
        dict(
            id=cat.target_id,
            valley=cat.name,
            reference=obs,
            AAR=AAR,
            Laabs2011=sites.Laabs2011,
            toe=toe,
            head=head,
        )
    ).to_csv(R / "crosswalk.csv", index=False)
    blocks = [list(range(i, j)) for i, j in [(0, 6), (6, 11), (11, 15), (15, 19), (19, 23)]]
    mat, L = readfields()
    rows = []
    extra = []
    fits = []
    for name, y in [("AAR", AAR), ("THAR", obs)]:
        be.obs = y
        for c in (9.3, 5.0):
            cv, met = model(c)
            train = be.linmodels(met)
            for fold, folds in [("all", [[]]), ("block5", blocks), ("pair", [[16, 21]])]:
                D, b = grids(84, 200) if fold == "all" else grids()
                est = {k: np.zeros(23) for k in ["one", "two", "Wgradient", "SB"]}
                for omit in folds:
                    key = omit if omit else np.arange(23)
                    loss = runloss(mat, L, weights, cv, y, D, b, omit)
                    if not omit:
                        fits.append(
                            assess(name + str(c), loss, D, b, mat, weights, met, y, check=True)
                        )
                    sw = posterior(loss, D, b)
                    I, d, bb, P, E, v = sampl(
                        loss,
                        D,
                        b,
                        sw,
                        mat,
                        weights,
                        met,
                        16384,
                        seed=77 if not omit else 515 + sum(omit),
                    )
                    del loss
                    if not np.isfinite(E[:, key]).all():
                        raise ValueError(
                            f"Undefined prediction in {name} {c} K, omitted sites {omit}"
                        )
                    est["SB"][key] = np.median(E[:, key], axis=0)
                    est["one"][key] = train(omit, "uniform")[key]
                    est["two"][key] = train(omit, "two")[key]
                    est["Wgradient"][key] = simplegradient(omit, met, y, train)[key]
                    if fold == "pair":
                        print(name, c, "pair", np.percentile(pair(E), [5, 50, 95]), flush=True)
                for method, e in est.items():
                    m = (
                        be.metrics(c, method, fold, e)
                        if fold != "pair"
                        else dict(c=c, method=method, sample=fold, pair=pair(e))
                    )
                    rows.append(
                        dict(
                            source=name,
                            target=delta(y),
                            targetPair=pair(y),
                            outside=np.sum((e < toe) | (e > head)) if fold != "pair" else None,
                            **m,
                        )
                    )
                    for i in range(23) if fold != "pair" else [16, 21]:
                        extra.append(
                            dict(
                                source=name,
                                c=c,
                                method=method,
                                sample=fold,
                                id=cat.target_id.iloc[i],
                                name=cat.name.iloc[i],
                                estimated=e[i],
                                y=y[i],
                                residual=e[i] - y[i],
                                belowtoe=toe[i] - e[i],
                                abovehead=e[i] - head[i],
                            )
                        )
                pd.DataFrame(rows).to_csv(R / "reconstruction.csv", index=False)
                pd.DataFrame(extra).to_csv(R / "sites.csv", index=False)
                pd.DataFrame(fits).to_csv(R / "aarfits.csv", index=False)
