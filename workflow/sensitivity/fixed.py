"""Test existence on the manuscript grid. Alpha=1 and replace with saturation at native GCM temperatures.
The latter is a sensitivity, not a thermodynamically adjusted sounding."""

import numpy as np
import pandas as pd
from core import (
    a,
    assess,
    cols,
    delta,
    grids,
    idx,
    model,
    obs,
    rmse,
    runloss,
    sitep,
    solve,
    weights,
)
from scipy.fft import ifft2
from scipy.sparse import csr_matrix
from terrain import spectral

from flow import limit
from model import Model
from paths import REVIEW as R
from states import profiles


def fixed(which):
    g = profiles()
    g["W"] = g[which]
    g["alpha"] = g.W / g.TCWV_mm
    g["H"] = g.h0 * g.alpha
    g["prior"] = g.weight
    g = g[g.H.between(500, 6000) & (g.H >= g.hmin)].reset_index(drop=True)
    m = Model(1)
    f = m.f
    par = np.column_stack(
        (
            g.direction_from_deg,
            np.log(g.speed),
            np.log(g.H),
            g.T_lowest_C,
            g.days / 212,
            np.zeros(len(g)),
        )
    )
    x, ok, info = m.transform(par)
    assert ok.all()
    np.testing.assert_allclose(g.W, info["TCWV_mm"])
    m0 = cols.assign(ids=a.profile).drop_duplicates("ids").set_index("T_C")
    ref = m0.actual_median.groupby(level=0).first()
    ref95 = m0.actual_p95.groupby(level=0).first()
    g["rel"] = g.W / g.T_lowest_C.map(ref)
    g["exceed"] = g.W > g.T_lowest_C.map(ref95)
    g["excess"] = g.W - g.TCWV_mm
    g["N"] = info["N_s"]
    g["NhU"] = 1500 * g.N / g.speed
    g["gam"] = info["gamma_K_km"]
    dest = R / f"{which}.npz"
    if not dest.exists():
        mat = np.empty((len(g), len(idx)))
        ll = np.zeros(len(g))
        out = np.empty_like(f.spectrum)
        for i, v in enumerate(x):
            theta = v[0] * np.pi / 180
            U, N, H, C = np.exp(v[1:5])
            M = f.pad
            spectral(
                f.k[0],
                f.l[:, 0],
                f.kh2,
                f.spectrum,
                -U * np.sin(theta),
                -U * np.cos(theta),
                N,
                H,
                1000.0,
                out,
            )
            r = (
                ifft2(out, overwrite_x=True).real[M:-M, M:-M]
                * C
                * 86400
                * f.season_days
                / g.days.iat[i]
            )
            if i % 235 == 0:
                np.testing.assert_allclose(
                    r, f.signed_orographic_field(v) / g.days.iat[i], atol=1e-7
                )
            mat[i] = r.ravel()[f.indices]
            ll[i] = limit(r, v[0], U, g.W.iat[i])
        np.savez(dest, mat=mat, ll=ll)
    z = np.load(dest)
    return g, z["mat"], z["ll"]


if __name__ == "__main__":
    D, b = grids(84, 200)
    rows = []
    for which, label in [("TCWV_mm", "fixed"), ("saturated_TCWV_mm", "native_saturation")]:
        g, mat, L = fixed(which)
        print(label, len(g), flush=True)
        for c in (9.3, 5.0):
            for melt in [5.0, 3.0] if label == "fixed" else [5.0]:
                cv, met = model(c, melt=melt)
                loss = runloss(mat, L, weights, cv, obs, D, b)
                key = f"{label}_{c:g}_k{melt:g}"
                best = loss.min((1, 2))
                good = np.sqrt(best / 23) * 100 <= 100
                di, bi = np.divmod(loss.reshape(len(g), -1).argmin(1), len(b))
                P = sitep(
                    mat,
                    np.arange(len(g)),
                    D[di],
                    b[bi],
                    *(
                        [
                            csr_matrix(weights).indices,
                            csr_matrix(weights).indptr,
                            csr_matrix(weights).data,
                        ]
                    ),
                )
                E = solve(P, met)
                err = rmse(E - obs)
                np.testing.assert_allclose(
                    err[np.isfinite(best)], 100 * np.sqrt(best[np.isfinite(best)] / 23), atol=0.001
                )
                assert np.array_equal(good, (err <= 100) & np.isfinite(best))
                assert (delta(E)[good] > 0).all()
                r = assess(key, loss, D, b, mat, weights, met, obs, a=g, check=True, n=8192)
                r.update(
                    Ninputs=len(g),
                    count100=sum(good),
                    count75=sum(err[np.isfinite(best)] <= 75),
                    dates=g.date[good].nunique(),
                    best=err[good].min(),
                    Wbest=g.W[np.argmin(best)],
                    Dbest=D[di[np.argmin(best)]],
                    days100=np.median(D[di[good]]),
                    W100=g.W[good].median(),
                    n70days=sum(np.min(loss[:, D <= 70], axis=(1, 2)) <= 23),
                )
                print(
                    [
                        (k, r[k])
                        for k in (
                            "count100",
                            "count75",
                            "dates",
                            "best",
                            "Dbest",
                            "days100",
                            "W100",
                            "n70days",
                        )
                    ],
                    flush=True,
                )
                g.assign(best_days=D[di], B=b[bi], rmse=err, delta=delta(E))[good][
                    [
                        "date",
                        "lat",
                        "lon",
                        "speed",
                        "T_lowest_C",
                        "W",
                        "alpha",
                        "best_days",
                        "B",
                        "rmse",
                        "delta",
                    ]
                ].to_csv(R / (key + ".csv"), index=False)
                rows.append(r)
                pd.DataFrame(rows).to_csv(R / "fixed_summary.csv", index=False)
                del loss
