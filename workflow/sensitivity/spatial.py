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
    readfields,
    rmse,
    runloss,
    sitep,
    solve,
    toe,
    weights,
    west,
)
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from paths import OUT, B
from paths import REVIEW as R
from refit import inputs

dem = Image.open(B / "publication-figures/figure1-location/inputs/uinta-dem-100m.tif")
assert dem.tag_v2[33922][3:5] == (470000.0, 4550000.0) and dem.tag_v2[33550][:2] == (100.0, 100.0)
r = np.array(dem, dtype=float)
q = np.load(R / "geometry.npz")
I, J, W, U, V = [q[k] for k in "IJWUV"]
z = r[V, U]
assert z.min() > 1500 and z.max() < 4300
south, east = np.gradient(r, 100)
N = south[V, U]
E = -east[V, U]
mag = np.hypot(N, E)


def mean(x):
    return np.bincount(J, weights=W * x)


d = cat[["target_id", "name", "lon"]].copy()
d["area"] = pd.read_csv(inputs / "sampling-areas.csv").polygon_area_km2
d["ELA"] = obs
d["toe"] = toe
d["head"] = head
d["relief"] = head - toe
d["z_mean"] = mean(z)
d["z_min"] = [z[J == j].min() for j in range(23)]
d["z_max"] = [z[J == j].max() for j in range(23)]
d["above_frac"] = mean(z >= obs[J])
d["mean_slope"] = mean(np.rad2deg(np.arctan(mag)))
above = z >= obs[J]
n = mean(above * N)
e = mean(above * E)
d["upper_aspect_deg"] = (np.rad2deg(np.arctan2(e, n)) + 360) % 360
d["upper_coherence"] = np.hypot(n, e) / mean(above * mag)
d["upper_north"] = n / mean(above * mag)


def choose(name, ok):
    A = mean(ok)
    d[name] = A
    print(name, round(A.min(), 4), np.where(A == 0)[0])
    if A.min() <= 0:
        return
    w = np.zeros_like(weights)
    np.add.at(w, (J[ok], I[ok]), W[ok])
    w /= A[:, None]
    np.testing.assert_allclose(w.sum(1), 1)
    return w


def integ(c, P, name):
    (t, g, snow, m) = model(c)[1]
    temp = t[J] - (z[:, None] - 3000) * g
    snow_frac = np.clip(1 - temp / 2, 0, 1) @ snow
    melt = m[J] * 365 / 12 * np.maximum(temp + 1, 0).sum(-1)
    d[name] = mean(P[J] * snow_frac - melt)
    print(
        name,
        "N W avg mm",
        d[name][:15].mean(),
        d[name][15:].mean(),
        "min max",
        d[name].min(),
        d[name].max(),
    )


wts = {
    "ela100": choose("at100", abs(z - obs[J]) <= 100),
    "ela200": choose("at200", abs(z - obs[J]) <= 200),
    "upper": choose("upper", above),
    "ela100up": choose("lift100", abs(z + 100 - obs[J]) <= 100),
}
print(d[["target_id", "area", "z_min", "z_max", "above_frac", "at100", "at200"]].round(3))
out = []
cor = []
mat, L = readfields()
D, b = grids(42, 100)
for c in (9.3, 5.0):
    data = np.load(OUT / f"posterior-{c:g}.npz")
    cv, met = model(c)
    medE = np.median(data["ELA"], axis=0)
    d[f"resid{c}"] = medE - obs
    for col in ("area", "relief", "above_frac", "upper_north", "mean_slope", "z_mean"):
        for region, mask in [("N", ~west), ("W", west), ("all", west | ~west)]:
            for kind, resid in [("signed", medE - obs), ("absolute", abs(medE - obs))]:
                r0, p0 = spearmanr(d[col][mask], resid[mask])
                cor.append(dict(c=c, region=region, metric=kind, var=col, rho=r0, p_unadj=p0))
    integ(c, np.median(data["precipitation"], axis=0), "terrain_balance" + str(c))
    for name, w in wts.items():
        if w is None:
            continue
        wc = csr_matrix(w)
        p = sitep(mat, data["ix"], data["days"], data["background"], wc.indices, wc.indptr, wc.data)
        e = np.median(np.vstack([solve(x, met) for x in np.array_split(p, 16)]), axis=0)
        loss = runloss(mat, L, w, cv, obs, D, b)
        o = assess(f"{c:g}K_" + name, loss, D, b, mat, w, met, obs, check=True, save=True)
        o.update(forward_rmse=rmse(e - obs), forward_rise=delta(e), forward_pair=pair(e))
        out.append(o)
        del loss
        pd.DataFrame(out).to_csv(R / "spatial.csv", index=False)
    d.to_csv(R / "geometry.csv", index=False)
    pd.DataFrame(cor).to_csv(R / "correlations.csv", index=False)
