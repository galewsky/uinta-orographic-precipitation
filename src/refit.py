"""Compare the manuscript fit with Munroe & Mickelson (2002) Table 2 THAR.
Adapted from manuscript/reproducibility/four_case/{invert,results}.py.
Fits both sets of ELAs and saves model draws for the primary maps and site plots.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from numba import config
from scipy.sparse import csr_matrix

from balance import season, solve
from invert import bg, cases, prior
from likelihood import grid
from model import Model
from paths import OUT, B, Q, S

inputs = B / "bayesian-sb-western-v1/inputs"
sites = pd.read_csv(inputs / "targets.csv")[["target_id", "name", "group", "ELA_m"]]
west = sites.group.eq("western8").to_numpy()
original = sites.ELA_m.to_numpy(dtype=float)
# Northern entries in glacier ID order. Oviatt Table 1 stays as printed.
thar = [
    3040,
    3136,
    3048,
    3068,
    3068,
    3128,
    3048,
    3084,
    3168,
    3156,
    3112,
    3080,
    3136,
    3036,
    2952,
    2988,
    2948,
    2888,
    2788,
]
weighted = [
    3115,
    3142,
    3084,
    3130,
    3135,
    3129,
    3176,
    3136,
    3231,
    3227,
    3187,
    3114,
    3142,
    3089,
    2976,
    3075,
    3059,
    2905,
    2861,
]
weber = [2610, 2520, 2524, 2610, 2680, 2670, 2800, 2770, 2570, 2700, 2770, 2710, 2700, 2780]
assert sites.target_id.tolist() == [*range(1, 16), *range(20, 28)]
np.testing.assert_array_equal(original, weighted[:15] + weber[:8])
common = np.array(thar[:15] + weber[:8], float)
sites["THAR040_m"] = common
sites["sensitivity_m"] = original
sites["ELA_m"] = common
z = np.load(inputs / "glacier-response.npz")
T = z["g6.5_c9.3_a1.0_T"]

D = (np.arange(84) + 0.5) * season.sum() / 84
np.testing.assert_array_equal(z["observed_ELA"], original)


def quant(x, w):
    # Reproduce the scalar NumPy 2.2.6 quicksort used for the archived fits.
    # SIMD quicksort can swap equal values with unequal weights, shifting the
    # interpolation points. Use the scalar path for the sort keys only.
    order = np.argsort(np.asarray(x, dtype=np.longdouble), kind="quicksort")
    p = w[order]
    return np.interp([0.05, 0.5, 0.95], (p.cumsum() - 0.5 * p) / p.sum(), np.asarray(x)[order])


def fit(tmp, obs, label):
    a = prior()
    f = Model(1).f
    w = csr_matrix(f.W)
    np.testing.assert_array_equal(f.observed, original)
    lim = np.load(Q / "limits.npy")
    weights = np.zeros((3, len(a)))
    for j, (name, p) in enumerate(a.groupby("file")):
        cache = np.load(S / "cache" / name)
        np.testing.assert_array_equal(p.profile, cache["idx"])
        np.testing.assert_allclose(p.alpha, cache["alpha"])
        fields = cache["field"]
        scale = D[None, :] / p.days.to_numpy()[:, None]
        dw = np.exp(-0.5 * (np.log(scale) / 0.35) ** 2) / D
        dw /= dw.sum(1, keepdims=True)
        wet = bg[None, None, :] <= lim[p.index, None, None] * D[None, :, None]
        weights[0, p.index] = (dw * wet.mean(2)).sum(1)
        for i, c in enumerate(cases, 1):
            curves = np.array([(z + (9.3 - c) / 0.0065, F, M, req) for z, F, M, req in f.curves])
            ll = grid(fields, scale, bg, w.indices, w.indptr, w.data, curves, obs)
            ll[~wet] = -np.inf
            weights[i, p.index] = (dw * np.exp(ll.astype(float)).mean(2)).sum(1)
            np.save(tmp / f"{i}-{name}.npy", ll)
        if j % 10 == 0:
            print("Integrated block", j + 1, "of 130", flush=True)
    weights *= a.prior.to_numpy()
    budget_fraction = weights[0].sum() / a.prior.sum()
    weights /= weights.sum(1, keepdims=True)
    if label == "weighted":
        np.testing.assert_allclose(weights[0], np.load(OUT / "weights-THAR.npy")[0])
    else:
        columns = pd.read_csv(Q / "columns.csv.gz")
        ok = columns.actual_median.notna().to_numpy()
        prior_row = dict(
            case="prior",
            budget_fraction=budget_fraction,
            fraction_above_GCM_p95=np.average(
                (columns.TCWV_mm > columns.actual_p95)[ok], weights=weights[0, ok]
            ),
        )
        for k, x in [
            ("TCWV", columns.TCWV_mm),
            ("relative", columns.TCWV_mm / columns.actual_median),
        ]:
            for suffix, v in zip(["lo", "mid", "hi"], quant(x.to_numpy()[ok], weights[0, ok])):
                prior_row[k + "_" + suffix] = v
        pd.DataFrame([prior_row]).to_csv(OUT / "prior.csv", index=False)
    np.save(OUT / f"weights-{label}.npy", weights)
    for h, c in enumerate(cases, 1):
        rng = np.random.default_rng(12162026)
        n = 8192
        ix = np.searchsorted(
            weights[h].cumsum(), (np.arange(n) + rng.random(None if c == 9.3 else n)) / n
        )
        sel = a.iloc[ix].reset_index(drop=True)
        d = np.empty(n)
        b = np.empty(n)
        P = np.empty((n, 23))
        for name, part in sel.groupby("file"):
            ll = np.load(tmp / f"{h}-{name}.npy", mmap_mode="r")
            fields = np.load(S / "cache" / name)["field"]
            for pos, sub in part.groupby("position"):
                base = sub.days.iloc[0]
                ids = sub.index.to_numpy()
                pdf = (
                    np.exp(ll[pos].astype(float) - 0.5 * (np.log(D / base)[:, None] / 0.35) ** 2)
                    / D[:, None]
                )
                cp = pdf.ravel().cumsum()
                ds, bs = np.unravel_index(
                    np.searchsorted(cp, rng.random(len(ids)) * cp[-1]), pdf.shape
                )
                d[ids] = D[ds]
                b[ids] = bg[bs]
                P[ids] = (
                    w
                    @ np.maximum(
                        fields[pos][None, :] * (d[ids] / base)[:, None] + b[ids, None], 0
                    ).T
                ).T
        assert (b <= lim[ix] * d + 1.0e-6).all()
        temp = T + (9.3 - c)
        fields_ela = np.vstack([solve(chunk, temp) for chunk in np.array_split(P, 16)])
        grid_p = np.exp(np.linspace(0, np.log(1e5), 4001))
        grid_ela = np.stack([solve(grid_p, t) for t in temp], axis=1)
        ll = -0.5 * (((grid_ela - obs) / 100) ** 2).sum(1)
        wt = np.exp(ll - ll.max())
        uniform_q = np.array([quant(v, wt) for v in grid_ela.T]).T
        uniform = uniform_q[1]
        if label == "THAR":
            params = np.column_stack(
                [
                    sel.direction_from_deg,
                    np.log(sel.speed),
                    np.log(sel.H),
                    sel.T_lowest_C,
                    d / season.sum(),
                    b,
                ]
            )
            np.savez_compressed(
                OUT / f"posterior-{c:g}.npz",
                ix=ix,
                params=params,
                observed=obs,
                ELA=fields_ela,
                precipitation=P,
                days=d,
                background=b,
            )
            for kind, arr in [
                ("uniform", uniform_q),
                ("orographic", np.quantile(fields_ela, [0.05, 0.5, 0.95], axis=0)),
            ]:
                for key, col in zip(["lo", "mid", "hi"], arr):
                    sites[f"{kind}_{c:g}_{key}"] = col
        med = np.median(fields_ela, axis=0)

        def rmse(e):
            return np.sqrt(np.mean((e - obs) ** 2))

        pw = P[:, west].mean(1)
        pn = P[:, ~west].mean(1)
        row = dict(
            targets=label,
            cooling_K=c,
            observed_rise_m=obs[~west].mean() - obs[west].mean(),
            uniform_rmse_m=rmse(uniform),
            orographic_rmse_m=rmse(med),
            uniform_rise_m=uniform[~west].mean() - uniform[west].mean(),
            orographic_rise_m=med[~west].mean() - med[west].mean(),
        )
        for key, x in [("west_mm", pw), ("north_mm", pn), ("ratio", pw / pn)]:
            for suffix, value in zip(["p05", "median", "p95"], np.quantile(x, [0.05, 0.5, 0.95])):
                row[key + "_" + suffix] = value
        for name, value in [
            ("uniform_mm", quant(grid_p, wt)),
            ("background_mm", np.quantile(b, [0.05, 0.5, 0.95])),
            ("days", np.quantile(d, [0.05, 0.5, 0.95])),
            (
                "draw_rmse_m",
                np.quantile(np.mean((fields_ela - obs) ** 2, axis=1) ** 0.5, [0.05, 0.5, 0.95]),
            ),
        ]:
            for suffix, v in zip(["p05", "median", "p95"], value):
                row[name + "_" + suffix] = v
        columns = pd.read_csv(Q / "columns.csv.gz")
        ok = columns.actual_median.notna().to_numpy()
        row["fraction_above_GCM_p95"] = np.average(
            (columns.TCWV_mm > columns.actual_p95)[ok], weights=weights[h, ok]
        )
        sites[f"{label}_{c:g}_uniform_m"] = uniform
        sites[f"{label}_{c:g}_orographic_m"] = med
        for name, x in [
            ("TCWV", columns.TCWV_mm),
            ("relative", columns.TCWV_mm / columns.actual_median),
        ]:
            for suffix, v in zip(["lo", "mid", "hi"], quant(x.to_numpy()[ok], weights[h, ok])):
                row[name + "_" + suffix] = v
        print(label, c, rmse(uniform), rmse(med), row["ratio_median"], flush=True)
        yield row


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        config.CACHE_DIR = os.environ["NUMBA_CACHE_DIR"] = scratch
        rows = []
        for label, obs in [("THAR", common), ("weighted", original)]:
            rows.extend(fit(Path(scratch), obs, label))
            if label == "THAR":
                sites.sort_values("target_id").to_csv(OUT / "primary.csv", index=False)
        pd.DataFrame(rows).to_csv(OUT / "fits.csv", index=False)
        sites.sort_values("target_id", inplace=True)
        table = (
            pd.read_csv(inputs / "targets.csv")[["target_id", "lon"]]
            .merge(sites, on="target_id")
            .sort_values("lon")
        )
        table.to_csv(OUT / "sites.csv", index=False)
        with (OUT / "sites.tex").open("w") as file:
            for _, r in table.iterrows():
                vals = [
                    str(r.target_id),
                    r["name"],
                    str(int(r.ELA_m)),
                    str(int(r.sensitivity_m)) if r.target_id < 20 else "--",
                ]
                vals += [
                    str(round(r[f"{k}_{tag}_mid"]))
                    for tag in ["9.3", "5"]
                    for k in ["uniform", "orographic"]
                ]
                print(" & ".join(vals) + r" \\", file=file)
        pri = pd.read_csv(OUT / "prior.csv").iloc[0]
        pd.DataFrame(
            [dict(case="prior", TCWV_mid=pri.TCWV_mid, relative_mid=pri.relative_mid)]
            + [
                dict(case=r["cooling_K"], TCWV_mid=r["TCWV_mid"], relative_mid=r["relative_mid"])
                for r in rows[:2]
            ]
        ).to_csv(OUT / "water.csv", index=False)
