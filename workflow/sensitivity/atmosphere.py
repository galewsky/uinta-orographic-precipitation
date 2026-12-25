import numpy as np
import pandas as pd
from core import a, cols, dprior, grids
from scipy.optimize import brentq
from scipy.special import ndtr

from paths import OUT, B, Q, S
from paths import REVIEW as R
from refit import quant
from states import reference

p = pd.read_csv(S / "profiles.csv")
g = reference().query("humid_inflow").copy()
# Native vertical integrated vapor flux, projected on the representative low-level wind
qv = []
uq = []
vq = []
for year in range(1850, 1860):
    ds = {
        v: dict(
            np.load(
                B / "gcm-seasonal-capacity-v1/inputs" / f"MPI-CFday-{v}-winter{year}-{year + 1}.npz"
            )
        )
        for v in ["hus", "ua", "va", "ps"]
    }
    r = ds["hus"]
    ps = ds["ps"]["values"].astype(float)
    bounds = (
        r["ap_bnds"][None, :, :, None, None]
        + r["b_bnds"][None, :, :, None, None] * ps[:, None, None, :, :]
    )
    wd = r["values"].astype(float) * abs(np.diff(bounds, axis=2)).squeeze(axis=2) / 9.80665
    for var, ls in [(1.0, qv), (ds["ua"]["values"], uq), (ds["va"]["values"], vq)]:
        temp = (wd * var).sum(1)
        lookup = {
            (float(t), float(lat), float(lon) - 360): temp[k, j, i]
            for k, t in enumerate(r["time"])
            for j, lat in enumerate(r["lat"])
            for i, lon in enumerate(r["lon"])
        }
        ls.extend(
            lookup[(x.model_time, x.lat, x.lon)] for x in p[p.winter_start == year].itertuples()
        )
np.testing.assert_allclose(qv, p.TCWV_mm)
p["projection"] = (uq * p.u + vq * p.v) / (p.speed**2 * p.TCWV_mm)
pi = p.weight.to_numpy()
pi /= pi.sum()
kk = a.profile.to_numpy()
a["transport"] = p.projection.to_numpy()[kk]
a["satrat"] = a.W / a.saturated_TCWV_mm
a["gN"] = np.sqrt(a.N2_moist_A13.clip(lower=0))
p["gN"] = np.sqrt(p.N2_moist_A13.clip(lower=0))
print(
    "Counts",
    len(g),
    len(p),
    sum(p.h0.between(500, 6000)),
    sum((p.h0 >= p.hmin) & (p.h0 <= 6000)),
    sum(p.h0 > 6000),
    sum(p.h0 < 500),
)
print(
    "Raw",
    [
        (key, quant(p[key].to_numpy(), pi).round(4))
        for key in [
            "gamma_K_km",
            "gN",
            "actual_equivalent_H_m",
            "h0",
            "speed",
            "TCWV_mm",
            "saturated_TCWV_mm",
            "projection",
        ]
    ],
)
print("N2 below zero", np.average(p.N2_moist_A13 <= 0, weights=pi))
# Analytically integrate alpha before budget and compare against quadrature
m0 = cols.actual_median.to_numpy()
p0 = cols.actual_p95.to_numpy()
key = np.argsort(kk)[::2]
np.testing.assert_array_equal(kk[key], np.arange(len(p)))
matched = np.isfinite(m0[key])
wg = p.TCWV_mm.to_numpy()
x0 = m0[key]
x1 = p0[key]
rows = []
for name, lo, hi in [
    ("initial", 0.0, np.inf),
    ("H500_6000", 500.0, 6000.0),
    ("stable", p.hmin.to_numpy(), 6000.0),
]:
    with np.errstate(divide="ignore"):
        c0 = ndtr(np.log(lo / p.h0.to_numpy()) / 0.5)
        c1 = ndtr(np.log(hi / p.h0.to_numpy()) / 0.5)
    mass = pi @ (c1 - c0)

    def C(x):
        return np.maximum(np.minimum(ndtr(np.log(x) / 0.5), c1) - c0, 0)

    def q(x, w, frac):
        return brentq(lambda b: (w @ np.nan_to_num(C(b / x))) - frac * (w @ (c1 - c0)), 1e-5, 1e3)

    z = dict(
        stage=name,
        mass=mass,
        exceed=1 - (pi @ np.nan_to_num(C(x1 / wg))) / ((pi * matched) @ (c1 - c0)),
    )
    for k, x, w in [("alpha", 1.0, pi), ("W", wg, pi), ("rel", wg / x0, pi * matched)]:
        for lab, frac in [("_05", 0.05), ("", 0.5), ("_95", 0.95)]:
            z[k + lab] = q(x, w, frac)
    rows.append(z)
D, b = grids(84, 200)
dw = dprior(D)
lims = np.load(Q / "limits.npy")
bc = np.searchsorted(b, lims[:, None] * D, side="right")
dwt = a.prior.to_numpy()[:, None] * dw * bc
dwt /= dwt.sum()
w0, w1, w2 = np.load(OUT / "weights-THAR.npy")
np.testing.assert_allclose(w0, dwt.sum(1), atol=1.0e-10)
rng = np.random.default_rng(888)
i, j = np.divmod(np.searchsorted(dwt.ravel().cumsum(), rng.random(120000)), len(D))
bg = b[(bc[i, j] * rng.random(len(j))).astype(int)]
print(
    "stage-budget fractional weight",
    np.sum((dw * bc).sum(1) * a.prior.to_numpy()) / len(b) / a.prior.sum(),
)
corr = []
for name, w in [
    ("stable_numerical", a.prior.to_numpy() / a.prior.sum()),
    ("budget", w0),
    ("cold", w1),
    ("warm", w2),
]:
    ok = np.isfinite(m0)
    rec = dict(
        stage=name,
        exceed=np.average(a.exceed[ok], weights=w[ok]),
        ESS=1 / (w @ w),
        nprofiles=len(np.unique(kk[w > 0])),
        Nnative_negative=w @ (a.N2_moist_A13.to_numpy() < 0),
        saturated_exceeded=w @ (a.satrat.to_numpy() > 1.0),
    )
    for k in [
        "alpha",
        "W",
        "rel",
        "excess",
        "TCWV_mm",
        "H",
        "N",
        "gam",
        "NhU",
        "speed",
        "T_lowest_C",
        "direction_from_deg",
        "gamma_K_km",
        "gN",
        "saturated_TCWV_mm",
        "satrat",
        "actual_equivalent_H_m",
        "h0",
        "transport",
    ]:
        v = a[k].to_numpy()
        mask = np.isfinite(v)
        rec[k + "_05"], rec[k], rec[k + "_95"] = quant(v[mask], w[mask])
    if name != "stable_numerical":
        if name == "budget":
            I, d, bb = i, D[j], bg
        else:
            f = np.load(OUT / ("posterior-9.3.npz" if name == "cold" else "posterior-5.npz"))
            I, d, bb = f["ix"], f["days"], f["background"]
        X = a.iloc[I][
            [
                "W",
                "alpha",
                "excess",
                "speed",
                "T_lowest_C",
                "H",
                "N",
                "gam",
                "TCWV_mm",
                "direction_from_deg",
            ]
        ].reset_index(drop=True)
        X["D"] = d
        X["B"] = bb
        X["water_transport"] = X.W * d * X.speed
        X["fraction_of_budget"] = bb / (d * lims[I])
        X["Bdaily"] = bb / d
        if name != "budget":
            P = f["precipitation"]
            X["Pw_day"] = P[:, 15:].mean(1) / d
            X["Pn_day"] = P[:, :15].mean(1) / d
            X["daily_contrast"] = X.Pw_day - X.Pn_day
            X["contrast"] = X.daily_contrast * d
            X["lake_flux7h"] = X.excess * 2.5e6 / (7 * 3600.0)
            X["lake_flux190"] = X.excess * 2.5e6 * X.speed / 190000.0
        for k in X.columns[10:]:
            rec[k + "_05"], rec[k], rec[k + "_95"] = np.percentile(X[k], [5, 50, 95])
        Y = X.corr(method="spearman")
        Y.index.name = "var"
        Y["state"] = name
        corr.append(Y.reset_index())
        print(
            name,
            "corr W - duration,wind,B",
            Y.loc["W", ["D", "speed", "B"]].astype(float).round(3).to_list(),
        )
    rows.append(rec)
pd.DataFrame(rows).to_csv(R / "stages.csv", index=False)
pd.concat(corr).to_csv(R / "parameters.csv", index=False)
print(
    pd.DataFrame(rows)[
        [
            "stage",
            "mass",
            "W",
            "alpha",
            "rel",
            "exceed",
            "speed",
            "direction_from_deg",
            "H",
            "gam",
            "N",
            "NhU",
            "D",
            "B",
            "fraction_of_budget",
            "saturated_exceeded",
            "transport",
            "satrat",
        ]
    ]
    .round(4)
    .to_string(index=False)
)
