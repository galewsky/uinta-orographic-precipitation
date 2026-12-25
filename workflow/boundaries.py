"""Redo the lake intersection and the sensitivity to the depth of the inflow layer."""

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

from paths import REVIEW, B


def lake():
    with rasterio.open(B / "orographic-ela-v2/inputs/dem-full-domain-1km.tif") as src:
        projection = src.crs
        grid = src.transform
        h0 = src.read(1)[::-1]
    with rasterio.open(B / "sources/chen-maloof-bonneville_vol_NAD83_CORS96_cychen_v1.tif") as src:
        frac = np.zeros_like(h0, dtype=np.float32)
        reproject(
            (src.read(1) > 0).astype(np.float32),
            frac,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=grid,
            dst_crs=projection,
            resampling=Resampling.average,
        )
    fraction = frac[::-1].copy()
    factor = 5.1328036293322075e10 / (fraction.sum() * 1e6)
    fraction *= factor
    area = np.clip(fraction, 0.0, 1.0)
    expected = h0 * (1 - area) + 1552 * area
    published = np.load(B / "bayesian-sb-western-v1/inputs/terrain-1km.npz")["terrain"]
    print(
        "Lake area factor",
        factor,
        "maximum difference in elevation (m)",
        np.max(abs(expected - published)),
    )
    assert abs(factor - 1.0000597) < 1.0e-5
    np.testing.assert_allclose(expected, published, rtol=0, atol=0.01)


def layers():
    rows = []
    for year in range(1850, 1860):
        ds = {}
        for var in ["ta", "hus", "ps", "ua", "va"]:
            with np.load(
                B
                / "gcm-seasonal-capacity-v1/inputs"
                / f"MPI-CFday-{var}-winter{year}-{year + 1}.npz"
            ) as f:
                ds[var] = f["values"][..., :3].astype(float)
                if var == "ta":
                    ap, b, lat = f["ap"], f["b"], f["lat"]
        ps = ds["ps"].ravel()
        temp, q, u, v = [
            ds[k].transpose(0, 2, 3, 1).reshape(-1, 47) for k in ("ta", "hus", "ua", "va")
        ]
        p = ap + b * ps[:, None]
        tv = temp * (1 + (1 / 0.622 - 1) * q)
        z = (
            287.05
            / 9.80665
            * np.cumsum(
                np.column_stack(
                    [
                        tv[:, 0] * np.log(ps / p[:, 0]),
                        0.5 * (tv[:, 1:] + tv[:, :-1]) * np.log(p[:, :-1] / p[:, 1:]),
                    ]
                ),
                axis=1,
            )
        )

        def height(x):
            return np.stack([np.interp(np.arange(100, 2001, 100), zi, xi) for zi, xi in zip(z, x)])

        U, V, T, Q, lnp = map(height, [u, v, temp, q, np.log(p)])
        rh = (
            Q
            * np.exp(lnp)
            / (0.622 + 0.378 * Q)
            / (611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)))
        )
        area = np.repeat(np.cos(np.deg2rad(lat)), 3)
        for lo, hi in [(100, 1000), (100, 1500), (100, 2000), (500, 2000)]:

            def avg(x):
                return x[:, lo // 100 - 1 : hi // 100].mean(1)

            east, north = avg(U), avg(V)
            bearing = np.degrees(np.arctan2(-east, -north)) % 360
            ok = (avg(rh) >= 0.65) & (east >= 2) & (bearing >= 225) & (bearing <= 315)
            days = ok.reshape(-1, 12).sum(0) @ area / area.sum()
            rows.append(dict(winter=year, lo=lo, hi=hi, profiles=ok.sum(), days=days))
    data = pd.DataFrame(rows)
    data.to_csv(REVIEW / "layers.csv", index=False)
    print(data.groupby(["lo", "hi"]).agg({"profiles": "sum", "days": "mean"}))
    np.testing.assert_allclose(
        data.groupby(["lo", "hi"]).days.mean(), [59.9, 64.7, 67.6, 68.2], atol=0.05, rtol=0
    )


if __name__ == "__main__":
    lake()
    layers()
