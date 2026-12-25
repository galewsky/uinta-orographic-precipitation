"""Independent, randomized repeat of the two-point integration over log H."""

import numpy as np
import pandas as pd
from core import a, delta, grids, med, model, obs, posterior, runloss, sampl, weights
from scipy.fft import ifft2
from terrain import spectral

from flow import limit
from model import Model
from paths import REVIEW as R


def new_states(seed=261217):
    q = a.copy()
    rand = np.random.default_rng(seed).random(q.profile.max() + 1)[q.profile.to_numpy()]
    phase = (rand + 0.5 * q.file.str.startswith("r1").to_numpy()) % 1
    width = np.log(6000 / q.hmin)
    q["H"] = q.hmin * np.exp(phase * width)
    q["alpha"] = q.H / q.h0
    q["W"] = q.alpha * q.TCWV_mm
    q["prior"] = q.weight * width * np.exp(-0.5 * (np.log(q.alpha) / 0.5) ** 2)
    return q


def terrain(subset):
    q = new_states()
    m = Model(1)
    f = m.f
    # One day of activity. The main model multiplies by D when fitting.
    x, ok, z = m.transform(
        np.column_stack(
            (
                q.direction_from_deg,
                np.log(q.speed),
                np.log(q.H),
                q.T_lowest_C,
                np.full(len(q), 1 / 212),
                np.zeros(len(q)),
            )
        )
    )
    assert ok.all()
    np.testing.assert_allclose(z["TCWV_mm"], q.W)
    ix = np.arange(subset, len(q), 3)
    buffer = np.empty_like(f.spectrum)
    mat = np.empty((len(ix), f.W.shape[1]))
    cap = np.empty(len(ix))
    for j, i in enumerate(ix):
        ang = np.deg2rad(x[i, 0])
        U, N, H, C = np.exp(x[i, 1:5])
        spectral(
            f.k[0],
            f.l[:, 0],
            f.kh2,
            f.spectrum,
            -U * np.sin(ang),
            -U * np.cos(ang),
            N,
            H,
            1000.0,
            buffer,
        )
        pad = f.pad
        r = ifft2(buffer, overwrite_x=True).real[pad:-pad, pad:-pad] * C * 86400 * 212
        if j % 1000 == 0:
            np.testing.assert_allclose(r, f.signed_orographic_field(x[i]), atol=1e-7)
            print(subset, j, len(ix), flush=True)
        cap[j] = limit(r, x[i, 0], U, q.W.iat[i])
        mat[j] = r.ravel()[f.indices]
    np.savez(R / f"new{str(subset)}.npz", ix=ix, mat=mat, cap=cap, W=q.W.to_numpy()[ix])


def compare():
    q = new_states()
    mat = np.empty((len(q), weights.shape[1]))
    cap = np.full(len(q), np.nan)
    for j in range(3):
        with np.load(R / f"new{j}.npz") as z:
            np.testing.assert_allclose(z["W"], q.W.to_numpy()[z["ix"]])
            mat[z["ix"]] = z["mat"]
            cap[z["ix"]] = z["cap"]
    assert np.isfinite(cap).all()
    D, b = grids(84, 200)
    rows = []
    for c in (9.3, 5.0):
        cv, met = model(c)
        loss = runloss(mat, cap, weights, cv, obs, D, b)
        sw = posterior(loss, D, b, a=q)
        wt = sw.sum(1)
        i, d, bg, P, E, v = sampl(loss, D, b, sw, mat, weights, met)
        del loss
        row = dict(
            c=c,
            seed=261217,
            neff=1 / (wt @ wt),
            W=med(q.W, wt),
            alpha=med(q.alpha, wt),
            rise=delta(np.median(E, axis=0)),
            rmse=np.mean((np.median(E, axis=0) - obs) ** 2) ** 0.5,
            ratio=np.median(P[:, 15:].mean(1) / P[:, :15].mean(1)),
        )
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(R / "independent_states.csv", index=False)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        terrain(int(sys.argv[1]))
    else:
        compare()
