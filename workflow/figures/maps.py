import json
import sqlite3

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from shapely import from_wkb, union_all
from shapely.affinity import scale

from paths import FIG, OUT, B

matplotlib.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import patheffects as pe
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

R = OUT
d = np.load(R / "fields-9.3.npz")
C = pd.read_csv(B / "bayesian-sb-western-v1/inputs/targets.csv")

outline_path = B / "uniform-precipitation-western-v1/inputs/targets.gpkg"
# Read the projected polygons from the archived GeoPackage.
with sqlite3.connect(outline_path.as_uri() + "?mode=ro", uri=True) as db:
    assert (
        db.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name='outlines'"
        ).fetchone()[0]
        == 32612
    )
    outlines = {}
    for target_id, blob in db.execute("SELECT target_id, geom FROM outlines"):
        if target_id not in set(C.target_id):
            continue
        assert blob[:2] == b"GP"
        envelope_bytes = [0, 32, 48, 48, 64][(blob[3] >> 1) & 7]
        geom = from_wkb(blob[8 + envelope_bytes :])
        outlines[target_id] = scale(geom, xfact=0.001, yfact=0.001, origin=(0, 0))
F1 = pd.read_csv(B / "publication-figures/figure1-location/glaciers-plotted.csv")
assert set(outlines) == set(C.target_id) == set(F1.target_id) and len(outlines) == 23
gpos = {
    20: (475, 4500),
    21: (478.8, 4496),
    22: (477, 4516),
    23: (488, 4499),
    24: (484, 4520),
    25: (492, 4524),
    26: (497, 4503),
    27: (502, 4516),
    1: (609, 4508),
    2: (608, 4517),
    3: (601, 4521),
    4: (596, 4525),
    5: (590, 4529),
    6: (583, 4530),
    7: (578, 4517),
    8: (574, 4534),
    9: (565, 4518),
    10: (561, 4532),
    11: (555, 4518),
    12: (550, 4535),
    13: (546, 4522),
    14: (530, 4520),
    15: (525, 4539),
}

outline_union = union_all(list(outlines.values())).buffer(0.5)
from plot_style import face, font_paths

plt.rcParams.update(
    {
        "font.family": face,
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "text.color": "#263238",
    }
)
with Image.open(B / "publication-figures/figure1-location/inputs/uinta-dem-100m.tif") as dem:
    topo = np.asarray(dem, dtype=float)
    dx, dy = dem.tag_v2[33550][:2]
    left, top = dem.tag_v2[33922][3:5]
    bounds = np.array([left, left + dem.width * dx, top - dem.height * dy, top]) / 1000
    np.testing.assert_allclose(bounds, [470, 622, 4485, 4550])
shade = LightSource(315, 45).hillshade(topo, vert_exag=1.5, dx=dx, dy=dy)
shade = 0.40 + 0.60 * shade
box = [470, 622, 4485, 4550]
x = d["x"] / 1000
y = d["y"] / 1000
extent = [x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5]
image_extent = bounds
mx = max(np.load(R / f"fields-{c}.npz")["SB_median"].max() for c in ["9.3", "5"])
vmax = int(np.ceil(mx / 1000) * 1000)
norm = Normalize(0, vmax)
cmap = plt.get_cmap("viridis")
trans = Transformer.from_crs(4326, 32612, always_xy=True)
fig = plt.figure(figsize=(7.45, 7.48))
for i, cool in enumerate(["9.3", "5"]):
    d = np.load(R / f"fields-{cool}.npz")
    visible = d["SB_median"]
    bottom = [0.574, 0.144][i]
    ax = fig.add_axes([0.079, bottom, 0.90, 0.384])
    ax.set_title(
        f"{'ab'[i]}   {float(cool):.1f} K cooling",
        loc="left",
        fontsize=10,
        fontweight="bold",
        pad=5,
    )
    roi = json.loads((R / f"fields-{cool}.json").read_text())["regional"]
    ax.set_title(
        "Upper Weber {:,.0f} mm     North flank {:,.0f} mm".format(
            roi["west_mm"][1], roi["north_mm"][1]
        ),
        loc="right",
        fontsize=8.5,
        pad=5,
    )
    ax.imshow(
        shade,
        cmap="gray",
        vmin=0,
        vmax=1,
        extent=image_extent,
        origin="upper",
        interpolation="nearest",
        rasterized=True,
    )
    field = d["SB_median"]
    ax.imshow(
        field,
        cmap=cmap,
        norm=norm,
        alpha=0.82,
        extent=extent,
        origin="lower",
        interpolation="nearest",
        rasterized=True,
    )
    levels = np.arange(1000, visible.max(), 1000)
    # Place contour labels clear of the glacier outlines, leaders and scale.
    label_sites = (
        {1000: [(526, 4497), (548, 4501), (569, 4498)], 2000: [(504, 4532)], 3000: [(487, 4494)]},
        {
            4000: [(544, 4507), (566, 4499), (610, 4527)],
            5000: [(496, 4534), (494, 4494)],
            6000: [(484, 4494)],
        },
    )
    for level in levels:
        cs = ax.contour(
            x, y, field, levels=[level], colors="white", linewidths=0.5, alpha=0.65, zorder=5
        )
        points = label_sites[i].get(level)
        if not points:
            continue
        labels = ax.clabel(
            cs, levels=[level], manual=points, fmt="%d", fontsize=6.7, inline=True, inline_spacing=3
        )
        for label in labels:
            label.set_color("#17232c")
            label.set_path_effects([pe.withStroke(linewidth=1.4, foreground="white", alpha=0.9)])
    for geom in outlines.values():
        for poly in geom.geoms:
            for ring in [poly.exterior, *poly.interiors]:
                ax.plot(
                    *ring.xy,
                    color="#14242c",
                    lw=0.7,
                    zorder=8,
                    path_effects=[pe.withStroke(linewidth=1.4, foreground="white", alpha=0.85)],
                )
    ax.scatter(
        C.x / 1000,
        C.y / 1000,
        s=10,
        facecolors="white",
        edgecolors="#161f27",
        linewidth=0.5,
        zorder=9,
    )
    for r in C.itertuples():
        ax.annotate(
            str(r.target_id),
            (r.x / 1000, r.y / 1000),
            xytext=gpos[r.target_id],
            textcoords="data",
            fontsize=7.4,
            weight="bold",
            color="#17232c",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.10", fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color="#17232c", lw=0.5),
            zorder=15,
        )
    ax.set_xlabel("")
    ax.set_ylabel("")
    # Geographic border ticks in the projected map, avoiding competing elevation contours.
    for lon in [-111, -110.5, -110]:
        lt = np.linspace(40, 42, 500)
        xx, yy = trans.transform(np.full_like(lt, lon), lt)
        xx /= 1000
        yy /= 1000
        loc = np.interp(box[2], yy, xx)
        ax.text(
            loc, box[2] - 1.4, f"{abs(lon):g}°W", fontsize=7, ha="center", va="top", clip_on=False
        )
    for lat in [40.6, 40.8, 41]:
        ln = np.linspace(-112, -109, 500)
        xx, yy = trans.transform(ln, np.full_like(ln, lat))
        xx /= 1000
        yy /= 1000
        loc = np.interp(box[0], xx, yy)
        ax.text(box[0] - 1.8, loc, f"{lat:g}°N", fontsize=7, ha="right", va="center", clip_on=False)
    ax.set(xlim=box[:2], ylim=box[2:], aspect="equal", xticks=[], yticks=[])
    for k, col in enumerate(["#263238", "white"]):
        ax.add_patch(
            Rectangle((591 + k * 10, 4490), 10, 0.5, fc=col, ec="#263238", lw=0.5, zorder=20)
        )
    ax.text(591, 4489, "0", fontsize=6.5, ha="center", va="top")
    ax.text(611, 4489, "20 km", fontsize=6.5, ha="center", va="top")
    ax.annotate(
        "N",
        xy=(615, 4544),
        xytext=(615, 4537),
        ha="center",
        fontsize=8,
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#263238"),
        zorder=20,
    )
    if i == 0:
        ax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="o",
                    mfc="white",
                    mec="#161f27",
                    markersize=4,
                    label="Glacier target",
                ),
                Line2D([], [], color="#14242c", lw=0.8, label="Glacier outline"),
            ],
            loc="lower left",
            bbox_to_anchor=(0.239, 0.011),
            framealpha=0.85,
            fontsize=7,
        )
cax = fig.add_axes([0.18, 0.069, 0.7, 0.019])
cb = fig.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=cmap),
    cax=cax,
    orientation="horizontal",
    ticks=np.arange(0, vmax + 1, 1000),
)
cb.set_label("Annual precipitation (mm water equivalent)", fontsize=8.5)
cb.ax.tick_params(labelsize=7)
fig.canvas.draw()
resolved = {
    fm.findfont(t.get_fontproperties(), fallback_to_default=False)
    for t in fig.findobj(Text)
    if t.get_text()
}
assert resolved.issubset(set(font_paths))
for ext in ["pdf"]:
    fig.savefig(
        FIG / f"figure3_precipitation.{ext}", dpi=400 if ext == "png" else 300, facecolor="white"
    )
fig.savefig(FIG / "figure3_precipitation-preview.png", dpi=200, facecolor="white")
