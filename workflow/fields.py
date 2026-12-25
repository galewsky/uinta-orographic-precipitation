"""Replay GCM-informed draws on the original 1 km terrain and validate all glacier totals."""

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from model import Model
from paths import BUILD
from paths import OUT as out
from paths import B as base

cool = sys.argv[1]
assert cool in ("9.3", "5")
source = out / f"posterior-{cool}.npz"
inputs = base / "bayesian-sb-western-v1/inputs"
model = Model(1)
# The stored activity fraction is D/212 with equal daily weights.
model.fmax = 1.0
f = model.f
draws = np.load(source)
params, valid, info = model.transform(draws["params"])
assert valid.all()
np.testing.assert_allclose(info["active_days"], draws["days"])
catalog = pd.read_csv(inputs / "targets.csv")
primary = pd.read_csv(out / "primary.csv")
np.testing.assert_array_equal(catalog.target_id, primary.target_id)
np.testing.assert_array_equal(primary.THAR040_m, draws["observed"])
terrain = np.load(inputs / "terrain-1km.npz")
x, y = terrain["x"], terrain["y"]
ix = np.flatnonzero((x >= 465000) & (x <= 627000))
iy = np.flatnonzero((y >= 4480000) & (y <= 4555000))
assert np.all(np.diff(x) == 1000) and np.all(np.diff(y) == 1000)
fields = np.empty((len(params), len(iy), len(ix)), dtype="float32")
replay = np.empty_like(draws["precipitation"])
# Identical wind, stability and scale height give the same linear transfer.
# Apply each draw's own activity, background and clipping before taking quantiles.
_, first, inverse = np.unique(params[:, :4], axis=0, return_index=True, return_inverse=True)
inverse = inverse.ravel()
for j, idx in enumerate(first):
    rows = np.flatnonzero(inverse == j)
    raw = f.signed_orographic_field(params[idx])
    factors = np.exp(params[rows, 4] - params[idx, 4])
    bg = params[rows, 5]
    annual = np.maximum(raw.ravel()[f.indices] * factors[:, None] + bg[:, None], 0)
    replay[rows] = annual @ f.W.T
    fields[rows] = np.maximum(raw[np.ix_(iy, ix)] * factors[:, None, None] + bg[:, None, None], 0)
    if j % 500 == 0:
        print(j, len(first), flush=True)
np.testing.assert_allclose(replay, draws["precipitation"], rtol=0, atol=1e-6)
q = [0.05, 0.5, 0.95]
west = replay[:, catalog.group.eq("western8")].mean(axis=1)
north = replay[:, catalog.group.eq("original15")].mean(axis=1)
regional = {
    name: np.quantile(values, q).tolist()
    for name, values in [("west_mm", west), ("north_mm", north), ("west_north_ratio", west / north)]
}
low, mid, high = np.quantile(fields, q, axis=0, overwrite_input=True)
np.savez_compressed(
    out / f"fields-{cool}.npz",
    x=x[ix],
    y=y[iy],
    SB_p05=low,
    SB_median=mid,
    SB_p95=high,
    SB_glacier_precip_quantiles=np.quantile(replay, q, axis=0),
)
meta = dict(
    posterior=str(source.relative_to(BUILD)),
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    resampled_draws=len(params),
    distinct_transfers=len(first),
    quantiles=q,
    regional=regional,
    max_glacier_precip_replay_error_mm=float(np.max(abs(replay - draws["precipitation"]))),
)
(out / f"fields-{cool}.json").write_text(json.dumps(meta, indent=2) + "\n")
print(meta)
