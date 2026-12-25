"""Independent repeat of Text S6. Fixed posterior draws, no refit or revised strip budget."""

import geopandas as gp
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.warp import Resampling, reproject
from scipy.fft import fft2, fftfreq, ifft2
from scipy.ndimage import map_coordinates
from terrain import spectral

from balance import solve
from model import Model
from paths import OUT, REVIEW, B
from refit import T


def terrain_at(h, dx):
    # Preserve the outer domain; cell centers align at all resolutions.
    m = 1000 // dx
    shape = np.multiply(h.shape, m)
    coords = [(np.arange(n) + 0.5) / m - 0.5 for n in shape]
    z = np.empty(shape)
    for j in range(0, len(z), 200):
        z[j : j + 200] = map_coordinates(
            h,
            np.meshgrid(coords[0][j : j + 200], coords[1], indexing="ij"),
            order=1,
            mode="nearest",
            prefilter=False,
        )
    with rasterio.open(B / "publication-figures/figure1-location/inputs/uinta-dem-100m.tif") as src:
        zlocal = np.empty((src.height * 100 // dx, src.width * 100 // dx), dtype=float)
        georef = rasterio.transform.from_origin(src.bounds.left, src.bounds.top, dx, dx)
        reproject(
            src.read(1),
            zlocal,
            src_crs=src.crs,
            src_transform=src.transform,
            dst_crs=src.crs,
            dst_transform=georef,
            resampling=Resampling.average,
        )
        i = int((src.bounds.bottom - 4140000) / dx)
        j = int((src.bounds.left - 200000) / dx)
        z[i : i + len(zlocal), j : j + zlocal.shape[1]] = zlocal[::-1]
    return z


def intersect(dx):
    glaciers = gp.read_file(
        B / "uniform-precipitation-western-v1/inputs/targets.gpkg", layer="outlines"
    ).set_index("target_id")
    weights = []
    for ix in [*range(1, 16), *range(20, 28)]:
        shape = glaciers.loc[ix].geometry
        x0, y0, x1, y1 = shape.bounds
        i, j = np.meshgrid(
            np.arange((x0 - 200000) // dx, (x1 - 200000) // dx + 1, dtype=int),
            np.arange((y0 - 4140000) // dx, (y1 - 4140000) // dx + 1, dtype=int),
        )
        x = 200000 + i * dx
        y = 4140000 + j * dx
        w = (
            shapely.area(shapely.intersection(shape, shapely.box(x, y, x + dx, y + dx)))
            / shape.area
        )
        ok = w > 0
        np.testing.assert_allclose(w.sum(), 1.0, rtol=0, atol=1.0e-8)
        weights.append((j[ok], i[ok], w[ok]))
    return weights


def change(E):
    return E[:, :15].mean(1) - E[:, 15:].mean(1)


def run(dx):
    model = Model(1)
    z = terrain_at(model.f.h, dx)
    pad = 100000 // dx
    h = np.pad(z - z.mean(), pad, mode="edge")
    a = np.sin(np.linspace(0, np.pi / 2, pad)) ** 2
    h *= np.r_[a, np.ones(z.shape[0]), a[::-1]][:, None]
    h *= np.r_[a, np.ones(z.shape[1]), a[::-1]][None, :]
    spec = fft2(h)
    del h, z
    k, l = [2 * np.pi * fftfreq(n, dx) for n in spec.shape[::-1]]
    kh = k[None, :] ** 2 + l[:, None] ** 2
    buffer = np.empty_like(spec)
    grid = intersect(dx)
    for c in (9.3, 5.0):
        f = np.load(OUT / f"posterior-{c:g}.npz")
        rows = np.random.default_rng(261224).choice(len(f["ix"]), 128, replace=False)[
            : 128 if dx == 500 else 64
        ]
        x, ok, _ = model.transform(f["params"][rows])
        assert ok.all()
        values = []
        for v in x:
            theta = np.deg2rad(v[0])
            U, N, H, C = np.exp(v[1:5])
            spectral(k, l, kh, spec, -U * np.sin(theta), -U * np.cos(theta), N, H, 1000.0, buffer)
            field = ifft2(buffer, overwrite_x=True).real[pad:-pad, pad:-pad]
            values.append(
                [w @ np.maximum(0, v[5] + field[j, i] * C * 86400 * 212) for j, i, w in grid]
            )
        E = solve(np.array(values), T + (9.3 - c))
        base = f["ELA"][rows]
        d = change(E) - change(base)
        print(
            "Spacing, cooling, N, drop change p05/median/p95, median per-site absolute change",
            dx,
            c,
            len(rows),
            np.percentile(d, [5, 50, 95]),
            np.median(abs(E - base)),
            flush=True,
        )
        yield pd.DataFrame(
            dict(
                dx=dx,
                c=c,
                draw=rows,
                delta_m=d,
                baseline_drop_m=change(base),
                refined_drop_m=change(E),
            )
        )


if __name__ == "__main__":
    pd.concat([row for dx in (500, 250) for row in run(dx)]).to_csv(
        REVIEW / "resolution.csv", index=False
    )
