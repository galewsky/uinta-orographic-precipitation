"""Secondary solver for model comparisons, omitted valleys and other sensitivity analyses."""

import time

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.sparse import csr_matrix

from balance import fractions
from invert import prior
from paths import OUT, Q, S
from paths import REVIEW as R
from refit import T, common, inputs, quant
from refit import z as archive
from thermo import primary

a = prior()
cols = pd.read_csv(Q / "columns.csv.gz")
a["W"] = a.TCWV_mm * a.alpha
np.testing.assert_allclose(a.W, cols.TCWV_mm)
np.testing.assert_allclose(a.T_lowest_C, cols.T_C)
a["rel"] = a.W / cols.actual_median
a["exceed"] = a.W > cols.actual_p95
a["excess"] = a.W - a.TCWV_mm
state = primary(a.T_lowest_C.to_numpy() + 273.15, a.H.to_numpy())
a["N"] = np.sqrt(state["N2"])
a["gam"] = state["gamma"] * 1000
a["NhU"] = a.N * 1500 / a.speed
obs = common
west = np.arange(23) >= 15
cat = pd.read_csv(inputs / "targets.csv")
# Munroe 2005 Table 1, MM02 Table 2, Oviatt 1994 Table 1
ntoe = np.array(
    [
        2760,
        3000,
        2800,
        2820,
        2780,
        2880,
        2680,
        2820,
        2840,
        2740,
        2680,
        2640,
        2960,
        2620,
        2880,
        2620,
        2580,
        2780,
        2580,
    ]
)
nhead = np.array(
    [
        3460,
        3340,
        3420,
        3440,
        3500,
        3500,
        3600,
        3480,
        3660,
        3780,
        3760,
        3740,
        3400,
        3660,
        3060,
        3540,
        3500,
        3050,
        3100,
    ]
)
toe = np.r_[ntoe[:15], cat.toe_m.to_numpy()[15:]]
head = np.r_[nhead[:15], cat.headwall_m.to_numpy()[15:]]


def thar(n, w):
    return toe + (head - toe) * np.where(west, w, n)


np.testing.assert_allclose(thar(0.4, 0.4)[:15], obs[:15])
geo = np.load(inputs / "terrain-1km.npz")
allwt = geo["weights"].reshape(23, -1)
idx = np.flatnonzero(allwt.sum(axis=0) > 0)
weights = allwt[:, idx]


def readfields(tau=1000):
    mat = np.empty((len(a), len(idx)))
    L = np.load(Q / "limits.npy")
    if tau == 1000:
        for name, u in a.groupby("file"):
            ca = np.load(S / "cache" / name)
            np.testing.assert_array_equal(u.profile, ca["idx"])
            np.testing.assert_allclose(u.alpha, ca["alpha"])
            mat[u.index] = ca["field"] / u.days.to_numpy()[:, None]
    else:
        t = 0 if tau == 500 else 1
        for i in range(3):
            d = np.load(R / f"tau{i}.npz")
            mat[d["idx"]] = d["fields"][t]
            L[d["idx"]] = d["limits"][t]
    return mat, L


def model(c=9.3, melt=5.0, gamma=6.5, dw=0, dn=0, jja=0, summer=0, wm=1, correction=0.0):
    t = archive[f"g{gamma:.1f}_c9.3_a1.0_T"].copy() if gamma != 6.5 else T.copy()
    t += 9.3 - c + np.where(west, dw, dn)[:, None] * (-1.0) + correction
    t[:, 5:8] += jja
    g = gamma * 0.001
    melt = np.where(west, melt * wm, melt)
    snow = (
        fractions * (1 - summer)
        + summer * np.array([0, 0, 0, 0, 31, 30, 31, 31, 30, 0, 0, 0]) / 153
    )
    zz = np.sort(
        np.column_stack(
            (
                np.full(23, -40000.0),
                np.full(23, 40000.0),
                (3000 + (t[:, :, None] - np.array([-1, 0, 2])) / g).reshape(23, -1),
            )
        ),
        axis=1,
    )
    temp = t[:, None, :] - g * (zz[:, :, None] - 3000)
    M = melt[:, None] * 365 / 12 * np.maximum(temp + 1, 0).sum(2)
    F = np.clip(1 - temp / 2, 0, 1) @ snow
    req = np.divide(M, F, out=np.full_like(M, np.inf), where=F > 0)
    # exact linear segments with elevation as a rational function of precipitation
    x = np.diff(zz)
    DF = np.diff(F)
    DM = np.diff(M)
    return np.ascontiguousarray(
        np.stack(
            [req[:, 1:], M[:, :-1] * x - zz[:, :-1] * DM, zz[:, :-1] * DF - F[:, :-1] * x, -DM, DF],
            2,
        )
    ), (t, g, snow, melt)


def balance(e, p, met):
    t, g, f, m = met
    temp = t - (e[..., None] - 3000) * g
    return p * (np.clip(1 - temp / 2, 0, 1) @ f) - m * 365 / 12 * np.maximum(temp + 1, 0).sum(-1)


def solve(p, met):
    lo = np.full_like(p, -15000.0, dtype=float)
    hi = lo + 30000
    for j in range(42):
        mid = (hi + lo) / 2
        ok = balance(mid, p, met) >= 0
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    # For snow-free sites the zero-melt plateau has no unique equilibrium line.
    return np.where(np.isfinite(p) & (p > 0), (hi + lo) * 0.5, np.nan)


@njit(cache=True, parallel=True)
def losses(mat, lim, inds, ptr, w, cv, obs, D, B, keep, sig, reg):
    # sum loss with optional random regional offset errors. Outputs 2*negative log likelihood.
    loss = np.full((len(mat), len(D), len(B)), np.inf, np.float32)
    nb = len(B)
    nw = np.sum(keep[15:])
    nn = np.sum(keep[:15])
    cw = reg**2 / (sig**2 + nw * reg**2)
    cn = reg**2 / (sig**2 + nn * reg**2)
    for i in prange(len(mat)):
        mx = np.searchsorted(B, D * lim[i], side="right")
        score = np.zeros((len(D), nb))
        ss = np.zeros((len(D), nb))
        # each glacier has an exact piecewise linear P(B). Sort pixels once per atmosphere.
        for j in range(23):
            if not keep[j]:
                continue
            st = ptr[j]
            en = ptr[j + 1]
            py = mat[i, inds[st:en]]
            ix = np.argsort(-py)
            for d in range(len(D)):
                k = 0
                area = 0.0
                val = 0.0
                h = cv.shape[1] - 1
                for b in range(mx[d]):
                    if score[d, b] > 222 * sig**2 and reg == 0.0:
                        continue
                    while k < len(ix) and py[ix[k]] * D[d] + B[b] > 0:
                        r = ix[k]
                        v = w[r + st]
                        area += v
                        val += v * py[r]
                        k += 1
                    p = area * B[b] + val * D[d]
                    if p <= 0:
                        score[d, b] = np.inf
                        continue
                    while h > 0 and cv[j, h - 1, 0] < p:
                        h -= 1
                    den = cv[j, h, 3] + p * cv[j, h, 4]
                    e = (cv[j, h, 1] + p * cv[j, h, 2]) / den - obs[j]
                    score[d, b] += e * e
                    if reg > 0:
                        ss[d, b] += e
            if reg > 0 and (j == 14 or j == 22):
                score -= ss * ss * (cn if j == 14 else cw)
                ss[:, :] = 0.0
        for d in range(len(D)):
            for b in range(mx[d]):
                l = score[d, b] / (sig * sig)
                if l <= 220:
                    loss[i, d, b] = l
    return loss


@njit(cache=True)
def sitep(mat, ids, d, b, inds, ptr, w):
    p = np.zeros((len(ids), 23))
    for j in range(23):
        for n in range(len(ids)):
            for k in range(ptr[j], ptr[j + 1]):
                p[n, j] += w[k] * max(b[n] + d[n] * mat[ids[n], inds[k]], 0.0)
    return p


def grids(nd=42, nb=100, top=5000):
    return (np.arange(nd) + 0.5) * 212 / nd, (np.arange(int(nb * top / 5000)) + 0.5) * 5000 / nb


def runloss(mat, L, w, cv, y, D, b, omit=(), sig=100.0, reg=0.0):
    wc = csr_matrix(w)
    return losses(
        mat, L, wc.indices, wc.indptr, wc.data, cv, y, D, b, ~np.isin(np.arange(23), omit), sig, reg
    )


def dprior(D, width=0.35, dc=1.0, a=a):
    prior = np.exp(-0.5 * (np.log(D[None, :] / (a.days.to_numpy()[:, None] * dc)) / width) ** 2) / D
    return prior / prior.sum(1, keepdims=True)


def posterior(loss, D, b, aw=0.5, width=0.35, dc=1.0, a=a):
    law = a.prior.to_numpy() * np.exp(-0.5 * np.log(a.alpha.to_numpy()) ** 2 * (aw**-2 - 4))
    dw = dprior(D, width, dc, a)
    sw = np.empty((len(a), len(D)))
    for i in range(0, len(a), 512):
        ids = slice(i, i + 512)
        sw[ids] = np.exp(loss[ids].astype(float) * (-0.5)).mean(2)
    sw *= dw * law[:, None]
    sw /= sw.sum()
    return sw


def sampl(loss, D, b, sw, mat, w, met, n=16384, seed=77):
    rng = np.random.default_rng(seed)
    ids = np.searchsorted(np.cumsum(sw.ravel()), (np.arange(n) + rng.uniform(size=n)) / n)
    I, J = np.divmod(ids, len(D))
    q = np.cumsum(np.exp(-0.5 * loss[I, J].astype(float)), axis=1)
    K = (q < q[:, [-1]] * rng.random((n, 1))).sum(1)
    d, bb = D[J], b[K]
    wc = csr_matrix(w)
    P = sitep(mat, I, d, bb, wc.indices, wc.indptr, wc.data)
    E = np.vstack([solve(p, met) for p in np.array_split(P, max(n // 512, 1))])
    return I, d, bb, P, E, loss[I, J, K]


def rmse(r):
    return np.mean(r * r, axis=-1) ** 0.5


def delta(E):
    return E[..., :15].mean(-1) - E[..., 15:].mean(-1)


def pair(E):
    return E[..., 21] - E[..., 16]


def med(v, ww):
    return quant(np.asarray(v), np.asarray(ww))[1]


def assess(
    name,
    loss,
    D,
    b,
    mat,
    w,
    met,
    y,
    aw=0.5,
    width=0.35,
    dc=1.0,
    a=a,
    n=16384,
    check=False,
    save=False,
):
    sw = posterior(loss, D, b, aw, width, dc, a)
    wt = sw.sum(1)
    I, d, bb, P, E, v = sampl(loss, D, b, sw, mat, w, met, n)
    if check:
        np.testing.assert_allclose(v, ((E - y) ** 2).sum(1) / 1e4, rtol=2.0e-6, atol=1.0e-7)
    if save:
        np.savez(R / f"draw-{name}.npz", I=I, d=d, b=bb, P=P, E=E, w=wt)
    pw, pn = P[:, 15:].mean(1), P[:, :15].mean(1)
    e = np.median(E, axis=0)
    res = e - y
    ok = a.rel.notna().to_numpy()
    data = dict(
        case=name,
        observed=delta(y),
        rise=delta(e),
        rmse=rmse(res),
        rmseN=rmse(res[:15]),
        rmseW=rmse(res[15:]),
        Broad_Swifts=pair(e),
        rmse_field=np.median(rmse(E - y)),
        min_rmse=rmse(E - y).min(),
        Pw=np.median(pw),
        Pn=np.median(pn),
        ratio=np.median(pw / pn),
        B=np.median(bb),
        D=np.median(d),
        alpha=med(a.alpha, wt),
        W=med(a.W, wt),
        excess=med(a.excess, wt),
        matched=med(a.rel[ok], wt[ok]),
        above=np.average(a.exceed[ok], weights=wt[ok]),
        U=med(a.speed, wt),
        dir=med(a.direction_from_deg, wt),
        H=med(a.H, wt),
        N=med(a.N, wt),
        NhU=med(a.NhU, wt),
        neff=1 / (wt @ wt),
        maxweight=wt.max(),
        share_B4750=np.mean(bb > 4750),
        share_alpha1=np.sum(wt[a.alpha.to_numpy() <= 1]),
    )
    for k, h in [
        ("ratio", pw / pn),
        ("B", bb),
        ("days", d),
        ("Pw", pw),
        ("Pn", pn),
        ("rise", delta(E)),
    ]:
        data[k + "_lo"], data[k + "_hi"] = np.percentile(h, [5, 95])
    for k in [
        "alpha",
        "W",
        "excess",
        "speed",
        "N",
        "H",
        "gam",
        "NhU",
        "direction_from_deg",
        "T_lowest_C",
    ]:
        data[k + "_lo"], _, data[k + "_hi"] = quant(a[k].to_numpy(), wt)
    print(
        name,
        *(round(data[k], 2) for k in ("rmse", "rise", "ratio", "W", "alpha", "D", "neff")),
        flush=True,
    )
    return data


if __name__ == "__main__":
    mat, L = readfields()
    for nd, nb in [(28, 100), (42, 100), (84, 200)]:
        D, b = grids(nd, nb)
        cv, met = model()
        t = time.time()
        loss = runloss(mat, L, weights, cv, obs, D, b)
        print(nd, nb, "timing", time.time() - t, flush=True)
        w0 = np.load(OUT / "weights-THAR.npy")[1]
        wt = posterior(loss, D, b).sum(1)
        print("distance", abs(wt - w0).sum(), flush=True)
        assess("test", loss, D, b, mat, weights, met, obs, check=True)
        del loss
