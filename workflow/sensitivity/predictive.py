"""Prior predictive check before the ELA likelihood. Equivalent to draw-then-screen. Does not enforce glacier toe limits."""

import numpy as np
import pandas as pd
from core import a, delta, dprior, grids, model, obs, pair, readfields, rmse, sitep, solve, weights
from scipy.sparse import csr_matrix

from paths import OUT
from paths import REVIEW as R

N = 131072
rng = np.random.default_rng(503)
D, b = grids(84, 200)
mat, L = readfields()
bc = np.searchsorted(b, L[:, None] * D, side="right")
joint = a.prior.to_numpy()[:, None] * dprior(D) * bc
joint /= joint.sum()
np.testing.assert_allclose(np.load(OUT / "weights-THAR.npy")[0], joint.sum(1))
i, j = np.divmod(
    np.searchsorted(joint.ravel().cumsum(), (rng.random(N) + np.arange(N)) / N), len(D)
)
B0 = b[(rng.random(N) * bc[i, j]).astype(int)]
wc = csr_matrix(weights)
P = sitep(mat, i, D[j], B0, wc.indices, wc.indptr, wc.data)
ok = (P > 0).all(axis=1)
Pn = P[ok, :15].mean(1)
Pw = P[ok, 15:].mean(1)
rows = []
for c in [9.3, 5.0]:
    met = model(c)[1]
    E = np.vstack([solve(q, met) for q in np.array_split(P[ok], 210)])
    r = dict(
        c=c,
        N=N,
        allpos=ok.mean(),
        Pw_gt_Pn=(Pw > Pn).mean(),
        rightsign=np.mean(delta(E) > 0),
        drop400plus=np.mean(delta(E) >= 400),
        drop_as_large=np.mean(delta(E) >= 436),
        near=np.mean(abs(delta(E) - 436) <= 50),
        pair200=np.mean(pair(E) >= 200),
        rms100=np.mean(rmse(E - obs) <= 100),
        rms100n=np.sum(rmse(E - obs) <= 100),
    )
    for v, x in [
        ("ratio", Pw / Pn),
        ("drop", delta(E)),
        ("pair", pair(E)),
        ("rmse", rmse(E - obs)),
        ("W", a.W.to_numpy()[i[ok]]),
    ]:
        r[v + "_05"], r[v], r[v + "_95"] = np.percentile(x, [5, 50, 95])
    rows.append(r)
print(pd.DataFrame(rows).T)
pd.DataFrame(rows).to_csv(R / "predictive.csv", index=False)
