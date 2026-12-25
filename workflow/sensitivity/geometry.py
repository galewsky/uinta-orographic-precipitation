"""Use Shapely 2 and the 100 m map DEM for fractional subcell tests."""

import sqlite3

import numpy as np
import shapely

from paths import REVIEW as R
from paths import B

db = sqlite3.connect(
    f"file:{B}/uniform-precipitation-western-v1/inputs/targets.gpkg?mode=ro", uri=True
)
W = []
I = []
J = []
U = []
V = []
with np.load(B / "bayesian-sb-western-v1/inputs/terrain-1km.npz") as h:
    w = h["weights"].reshape(23, -1)
    idx = np.where(w.sum(0) > 0)[0]
for j, t in enumerate(list(range(1, 16)) + list(range(20, 28))):
    (b,) = db.execute("select geom from outlines where target_id=?", (t,)).fetchone()
    g = shapely.from_wkb(b[8 + 8 * [0, 4, 6, 6, 8][(b[3] >> 1) & 7] :])
    x0, y0, x1, y1 = g.bounds
    ix, iy = np.meshgrid(
        np.arange(int((x0 - 470000) / 100), int((x1 - 470000) / 100) + 1),
        np.arange(int((y0 - 4485000) / 100), int((y1 - 4485000) / 100) + 1),
    )
    x = ix.ravel() * 100 + 470000
    y = iy.ravel() * 100 + 4485000
    boxes = shapely.box(x, y, x + 100, y + 100)
    shapely.prepare(g)
    z = shapely.contains(g, boxes)
    p = (~z) & shapely.intersects(g, boxes)
    a = z.astype(float) * 1e4
    a[p] = shapely.area(shapely.intersection(g, boxes[p]))
    a /= g.area
    k = a > 0
    assert abs(a.sum() - 1) < 1.0e-8
    i = (y[k] - 4140000) // 1000 * 540 + (x[k] - 200000) // 1000
    sub = np.searchsorted(idx, i)
    np.testing.assert_array_equal(idx[sub], i)
    np.testing.assert_allclose(w[j, idx], np.bincount(sub, a[k], minlength=len(idx)), atol=1.0e-8)
    I.extend(sub)
    J.extend([j] * len(sub))
    W.extend(a[k])
    U.extend(ix.ravel()[k])
    V.extend(649 - iy.ravel()[k])
np.savez(R / "geometry.npz", I=I, J=J, W=W, U=U, V=V)
print("Subpixels", len(I), min(U), max(U), min(V), max(V))
