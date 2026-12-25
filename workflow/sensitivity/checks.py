import benchmark as be
import numpy as np
import pandas as pd
from benchmark import linmodels
from core import (
    assess,
    cat,
    delta,
    grids,
    model,
    obs,
    readfields,
    rmse,
    runloss,
    sitep,
    toe,
    weights,
    west,
)
from fixed import fixed
from PIL import Image
from reconstruct import AN, AW
from scipy.sparse import csr_matrix

from paths import OUT, B
from paths import REVIEW as R


def spatial_balance():
    z = np.array(
        Image.open(B / "publication-figures/figure1-location/inputs/uinta-dem-100m.tif"),
        dtype=float,
    )
    q = np.load(R / "geometry.npz")
    I, J, W, U, V = [q[k] for k in "IJWUV"]
    z = z[V, U]
    out = []
    for c in [9.3, 5.0]:
        data = np.load(OUT / f"posterior-{c:g}.npz")
        ii = data["ix"]
        dd = data["days"]
        bb = data["background"]
        tc, g, snow, m = model(c)[1]
        for dz in (0.0, 100.0):
            temp = tc[J] - (z[:, None] + dz - 3000) * g
            F = np.clip(1 - temp / 2, 0, 1) @ snow
            melt = m[J] * 365 / 12 * np.maximum(temp + 1, 0).sum(-1)
            ww = np.zeros_like(weights)
            np.add.at(ww, (J, I), F * W)
            wc = csr_matrix(ww)
            Ps = sitep(mat, ii, dd, bb, wc.indices, wc.indptr, wc.data)
            M = np.bincount(J, weights=W * melt)
            Mb = Ps - M
            for j in range(23):
                r = dict(
                    c=c,
                    dz=dz,
                    id=cat.target_id[j],
                    name=cat.name[j],
                    M=M[j],
                    snow=np.median(Ps[:, j]),
                    net_med=np.median(Mb[:, j]),
                    net_p05=np.percentile(Mb[:, j], 5),
                    net_p95=np.percentile(Mb[:, j], 95),
                    positive=np.mean(Mb[:, j] > 0),
                    uniform_P_net=np.median(data["precipitation"][:, j]) * ww.sum(1)[j] - M[j],
                )
                out.append(r)
    pd.DataFrame(out).to_csv(R / "balance.csv", index=False)


def extra():
    rows = []
    summ = []
    for c in (9.3, 5.0):

        def fit(tag, y=obs, sig=100.0, reg=0.0, v=(), top=5000, **opts):
            cv, met = model(c, **opts)
            D, b = grids(42, 100, top)
            ll = runloss(mat, L, weights, cv, y, D, b, v, sig, reg)
            r = assess(f"{c:g}_" + tag, ll, D, b, mat, weights, met, y, check=sig == 100 and not v)
            rows.append(r)
            pd.DataFrame(rows).to_csv(R / "additional.csv", index=False)

        fit("cor05", sig=100 / np.sqrt(2), reg=100 / np.sqrt(2))
        fit("no15", v=[14])
        fit("west_warmer2", dw=-2, top=8000)
        fit(
            "extra_west_JJA2",
            correction=-2.0 * west[:, None] * np.isin(np.arange(12), [5, 6, 7])[None, :],
        )
        fit("both_melt3_JJA-1.5", jja=-1.5, melt=3.0)
        fit("summer15B8k", summer=0.15, top=8000)
        fit(
            "triallake",
            correction=-0.688
            * pd.read_csv(R / "station_weights.csv")["828"].to_numpy()[:, None]
            * np.isin(np.arange(12), [5, 6, 7])[None, :],
        )
        f = np.load(OUT / f"posterior-{c:g}.npz")
        data = pd.read_csv(R / f"predictions-fine-{c:g}.csv")
        m = f["ELA"][:, 14]
        r = dict(
            c=c,
            med15=np.median(m),
            p_below=np.mean(m < toe[14]),
            sole15=rmse(np.delete(np.median(f["ELA"], 0) - obs, 14)),
            w8=rmse(data.west8_SB.to_numpy()[15:] - obs[15:]),
        )
        for tag, y in [("thar", obs), ("aar", np.r_[AN, AW])]:
            be.obs = y
            for d in [0.0, 1.0, 2.0, 3.0]:
                met = model(
                    c, correction=-d * west[:, None] * np.isin(np.arange(12), [5, 6, 7])[None, :]
                )[1]
                e = linmodels(met)([], "uniform")
                r[tag + "_WJJA_" + str(d)] = delta(e)
        summ.append(r)
    pd.DataFrame(summ).to_csv(R / "diagnostics.csv", index=False)


def native():
    rows = []
    for c in [9.3, 5.0]:
        q = pd.read_csv(R / f"fixed_{c:g}_k5.csv")
        g, ms, limits = fixed("TCWV_mm")
        keys = ["date", "lat", "lon"]
        z = q.merge(g[keys + ["rel", "exceed", "weight", "winter_start"]], on=keys)
        assert len(z) == len(q)
        r = dict(
            c=c,
            n=len(z),
            dates=z.date.nunique(),
            winters=z.winter_start.nunique(),
            nMatched=z.rel.notna().sum(),
            nAbove=z.exceed.sum(),
            nOrigp95=(z.W > 10.72).sum(),
            share_adm=z.weight.sum() / g.weight.sum(),
            med_ratio=z.rel.median(),
            minW=z.W.min(),
            maxW=z.W.max(),
        )
        rows.append(r)
    pd.DataFrame(rows).to_csv(R / "fixed_matches.csv", index=False)


def lake():
    rows = []

    def q(t):
        es = 6.112 * np.exp(17.67 * t / (t + 243.5))
        return 0.622 * es / (830 - 0.378 * es)

    for tl in [0.0, 5.0, 10.0]:
        for ta in [-5.0, -10.0]:
            for rh in [0.65, 0.8, 0.95]:
                for cover in [0.0, 0.5]:
                    for ce in [0.001, 0.0013, 0.002]:
                        qs = q(tl)
                        ea = rh * 6.112 * np.exp(17.67 * ta / (ta + 243.5))
                        qa = 0.622 * ea / (830 - 0.378 * ea)
                        gain = 1.0 * ce * (qs - qa) * 190000 * (1 - cover)
                        rows.append(
                            dict(
                                Tlake=tl,
                                Tair=ta,
                                RH=rh,
                                ice=cover,
                                CE=ce,
                                delta_q_gkg=(qs - qa) * 1e3,
                                gain=gain,
                                flux_v75ms=gain * 2.5e6 * 7.5 / 190000,
                            )
                        )
    pd.DataFrame(rows).to_csv(R / "bulk.csv", index=False)


if __name__ == "__main__":
    mat, L = readfields()
    spatial_balance()
    native()
    lake()
    extra()
