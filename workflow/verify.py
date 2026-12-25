"""Check the primary and weighted fits, field replay and site tables."""

import hashlib
import json

import numpy as np
import pandas as pd

from paths import OUT as root
from paths import B as base

sites = pd.read_csv(root / "sites.csv")
fits = pd.read_csv(root / "fits.csv")
assert len(sites) == 23 and len(fits) == 4
west = sites.target_id.ge(20).to_numpy()
assert west.sum() == 8
np.testing.assert_array_equal(sites.ELA_m, sites.THAR040_m)
np.testing.assert_array_equal(sites.ELA_m[west], sites.sensitivity_m[west])
table = (root / "sites.tex").read_text().splitlines()
assert len(table) == len(sites)
for line, (_, r) in zip(table, sites.iterrows()):
    row = [v.strip() for v in line.rstrip(" \\").split("&")]
    assert row[:4] == [
        str(r.target_id),
        r["name"],
        str(round(r.ELA_m)),
        str(round(r.sensitivity_m)) if r.target_id < 20 else "--",
    ]
    assert list(map(int, row[4:])) == [
        round(r[f"{model}_{temp}_mid"])
        for temp in ("9.3", "5")
        for model in ("uniform", "orographic")
    ]
for row in fits.itertuples():
    c = f"{row.cooling_K:g}"
    obs = (sites.ELA_m if row.targets == "THAR" else sites.sensitivity_m).to_numpy()
    np.testing.assert_allclose(obs[~west].mean() - obs[west].mean(), row.observed_rise_m)
    for model in ["uniform", "orographic"]:
        e = sites[f"{row.targets}_{c}_{model}_m"].to_numpy()
        np.testing.assert_allclose(
            e[~west].mean() - e[west].mean(), getattr(row, model + "_rise_m")
        )
        np.testing.assert_allclose(
            np.sqrt(np.mean((e - obs) ** 2)), getattr(row, model + "_rmse_m")
        )
        assert (abs(e - obs) < 100).sum() == (22 if model == "orographic" else 0)
        if model == "uniform":
            assert (e[west] > obs[west]).all() and (e[~west] < obs[~west]).all()
    w = np.load(root / f"weights-{row.targets}.npy")
    np.testing.assert_allclose(w.sum(1), 1.0)
    if row.targets != "THAR":
        continue
    src = root / f"posterior-{c}.npz"
    meta = json.loads((root / f"fields-{c}.json").read_text())
    assert hashlib.sha256(src.read_bytes()).hexdigest() == meta["sha256"]
    assert meta["max_glacier_precip_replay_error_mm"] < 1e-6
    d = np.load(src)
    ordered = sites.sort_values("target_id")
    np.testing.assert_array_equal(d["observed"], ordered.ELA_m)
    np.testing.assert_allclose(np.median(d["ELA"], axis=0), ordered[f"orographic_{c}_mid"])
    p = d["precipitation"]
    np.testing.assert_allclose(
        np.quantile(p, [0.05, 0.5, 0.95], axis=0),
        np.load(root / f"fields-{c}.npz")["SB_glacier_precip_quantiles"],
    )
    np.testing.assert_allclose(
        np.quantile(p[:, 15:].mean(1) / p[:, :15].mean(1), [0.05, 0.5, 0.95]),
        [row.ratio_p05, row.ratio_median, row.ratio_p95],
    )
    thresholds = np.load(base / "manuscript/reproducibility/four_case/limits.npy")
    assert (d["background"] <= d["days"] * thresholds[d["ix"]] + 1e-6).all()
print("Checked 23 sites, eight fits, both mapped ensembles and Table S1.")

# Check the new calendar independently at every sampled ELA, using monthly totals.
days = np.array([31, 28, 31, 30, 0, 0, 0, 0, 0, 31, 30, 31])
g = np.load(base / "bayesian-sb-western-v1/inputs/glacier-response.npz")
for c in ["9.3", "5"]:
    d = np.load(root / f"posterior-{c}.npz")
    np.testing.assert_allclose(d["params"][:, 4], d["days"] / 212)
    assert np.all((d["days"] > 0) & (d["days"] < 212))
    t = g["g6.5_c9.3_a1.0_T"] + (9.3 - float(c)) - 0.0065 * (d["ELA"][:, :, None] - 3000)
    snowfall = (d["precipitation"][:, :, None] * (days / 212) * np.clip(1 - t / 2, 0, 1)).sum(
        axis=2
    )
    melt = 5 * 365 / 12 * np.maximum(t + 1, 0).sum(axis=2)
    np.testing.assert_allclose(snowfall, melt, atol=1e-6, rtol=0)
    print(c, "K maximum absolute mass imbalance (mm)", np.max(abs(snowfall - melt)))
monthly = pd.read_csv(root / "uinta_monthly.csv")
parts = monthly.groupby(monthly.month.isin([12, 1, 2]))[["days", "mm"]].sum()
assert (parts.iloc[1] / parts.sum() * 100).round().eq(43).all()
np.testing.assert_array_equal((parts.mm / parts.days).round(2), [2.72, 2.76])
