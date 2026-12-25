"""Independent replay of principal meteorological inputs from local data subsets."""

import hashlib
import json

import numpy as np
import pandas as pd
from pyproj import Transformer

from paths import B as base

w12 = base / "gcm-informed-west12-v1"
sb = base / "bayesian-sb-western-v1/inputs"
mpi = base / "gcm-seasonal-capacity-v1"


def same(x, y, tol=1e-7):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


# Representative locations, station selection, baseline and gridded sampling.
s = pd.read_csv(base / "full-glacier-inverse-v1/inputs/temperature-stations.csv")
t = pd.read_csv(base / "mountain-constraints-v1/inputs/station-monthly.csv")
target = pd.read_csv(sb / "targets.csv")
xy = Transformer.from_crs(4326, 32612, always_xy=True)
x, y = xy.transform(s.lon.to_numpy(), s.lat.to_numpy())
distance = np.hypot(x - target.x.values[:, None], y - target.y.values[:, None])
ids = np.argsort(distance, axis=1)[:, :3]
assert len(np.unique(ids)) == 10
assert s.T_complete_months.eq(120).all()
weights = np.zeros_like(distance)
np.put_along_axis(
    weights, ids, 1 / np.maximum(np.take_along_axis(distance, ids, 1), 1000) ** 2, axis=1
)
weights /= weights.sum(axis=1)[:, None]
temps = t.pivot(index="id", columns="month", values="T_C").loc[s.id].to_numpy()
T = weights @ (temps - 0.0065 * (3000 - s.elevation_m.values[:, None])) - 9.3
same(T, np.load(sb / "glacier-response.npz")["g6.5_c9.3_a1.0_T"])
westdist = np.take_along_axis(distance, ids, 1)[15:] / 1000
assert len(np.unique(ids[15:])) == 3
print(
    "Station counts, western distances (km)",
    len(s),
    len(np.unique(ids)),
    westdist.min(),
    westdist.max(),
)
z = np.load(sb / "terrain-1km.npz")
field = np.load(base / "orographic-ela-v2/results/field-distributed_W_1km.npz")
same(z["terrain"], field["terrain"])
same(z["weights"].sum((1, 2)), np.ones(23))
a = pd.read_csv(sb / "sampling-areas.csv")
same(a.polygon_area_km2, a.sampled_area_km2)
print("Terrain and glacier areas verified", z["terrain"].shape)
# Header and subset integrity, all daily profiles in the 12 cells.
inventory = {}
for v in ["ta", "hus", "ps", "ua", "va"]:
    meta = json.loads((mpi / "results" / f"download-{v}.json").read_text())
    assert "lgm/r1i1p1f1/CFday/" + v + "/gn/v20190710" in meta["url"]
    inventory.update({item["file"]: item["sha256"] for item in meta["seasons"]})
g = pd.read_csv(base / "thermodynamic-inversion-v1/gcm-profiles.csv.gz")
g = g[g.lon.isin([-120.0, -118.125, -116.25])]
assert g.groupby(["lat", "lon"]).ngroups == 12


def es(T):
    return 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


groups = []
for year in range(1850, 1860):
    ds = {}
    for v in ["ta", "hus", "ps", "ua", "va"]:
        p = mpi / "inputs" / f"MPI-CFday-{v}-winter{year}-{year + 1}.npz"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == inventory[p.name]
        with np.load(p) as f:
            ds[v] = f["values"][..., :3].astype(float)
            if v == "ta":
                d = {k: f[k] for k in ("ap", "b", "ap_bnds", "b_bnds", "time", "lat", "lon")}
    time, lat, lon = np.meshgrid(d["time"], d["lat"], d["lon"][:3] - 360, indexing="ij")
    sample = g[g.winter_start == year].set_index(["model_time", "lat", "lon"])
    # Decimal serialization may shift a grid center by the last binary digit.
    index = pd.MultiIndex.from_arrays([np.round(a.ravel(), 7) for a in (time, lat, lon)])
    sample.index = pd.MultiIndex.from_arrays(
        [np.round(a, 7) for a in sample.index.to_frame(index=False).values.T]
    )
    sample = sample.loc[index]
    ps = ds["ps"].ravel()
    T, q, u, v = [ds[k].transpose(0, 2, 3, 1).reshape(-1, 47) for k in ("ta", "hus", "ua", "va")]
    p = d["ap"] + d["b"] * ps[:, None]
    dp = abs(np.diff(d["ap_bnds"] + d["b_bnds"] * ps[:, None, None], axis=2))[:, :, 0]
    same((q * dp).sum(1) / 9.80665, sample.TCWV_mm)
    qs = np.where(p >= 10000, 0.622 * es(T) / (p - 0.378 * es(T)), q)
    same((qs * dp).sum(1) / 9.80665, sample.saturated_TCWV_mm)
    same(T[:, 0] - 273.15, sample.T_lowest_C)
    tv = T * (1 + (1 / 0.622 - 1) * q)
    dz = np.column_stack(
        [
            tv[:, 0] * np.log(ps / p[:, 0]),
            (tv[:, 1:] + tv[:, :-1]) / 2 * np.log(p[:, :-1] / p[:, 1:]),
        ]
    )
    heights = 287.05 / 9.80665 * np.cumsum(dz, axis=1)

    def interp(values):
        return np.stack(
            [np.interp(np.arange(100, 1501, 100), z, vv) for z, vv in zip(heights, values)]
        )

    uq, vq = interp(u).mean(1), interp(v).mean(1)
    hq = interp(q)
    rh = (hq * np.exp(interp(np.log(p))) / (0.622 + 0.378 * hq) / es(interp(T))).mean(1)
    angle = np.degrees(np.arctan2(-uq, -vq)) % 360
    ok = (rh >= 0.65) & (uq >= 2) & (angle >= 225) & (angle <= 315)
    same(rh, sample.RH_water)
    same(uq, sample.u)
    same(vq, sample.v)
    np.testing.assert_array_equal(ok, sample.humid_inflow)
    groups.append((year, len(sample), int(ok.sum())))
print("Model winter, profiles, humid westerlies", groups)
g = g[g.humid_inflow]
assert len(g) == 7773
retained = g[g.T_lowest_C.between(-30, 10) & g.speed.between(2, 30)]
assert len(retained) == 7768
a = pd.read_csv(w12 / "profiles.csv")
for k in ["model_time", "lat", "lon", "T_lowest_C", "speed", "TCWV_mm", "direction_from_deg"]:
    same(a[k], retained[k])
print(
    "Verified all 50 meteorological input subsets, 7773 humid profiles and 7768 eligible profiles."
)
