import hashlib
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import shapes
from shapely.affinity import scale
from shapely.geometry import shape

from paths import FIG, B

matplotlib.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import patheffects as pe
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from pypdf import PdfReader

R = FIG
paths = [
    B / "bayesian-sb-western-v1/inputs/targets.csv",
    B / "uniform-precipitation-western-v1/inputs/targets.gpkg",
    B / "uniform-precipitation-western-v1/inputs/temperature-weights.csv",
    B / "full-glacier-inverse-v1/inputs/temperature-stations.csv",
    B / "orographic-ela-v2/inputs/dem-full-domain-1km.tif",
    B / "sources/chen-maloof-bonneville_vol_NAD83_CORS96_cychen_v1.tif",
    B / "publication-figures/figure1-location/inputs/uinta-dem-100m.tif",
]
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
C = pd.read_csv(paths[0])
G = gpd.read_file(paths[1], layer="outlines")
G = G[G.target_id.isin(C.target_id)].sort_values("target_id")
W = pd.read_csv(paths[2])
W = W[(W.case == "g6.5_c9.3_a1.0") & W.target_id.isin(C.target_id)]
S = pd.read_csv(paths[3])
S = S[S.id.isin(W.station_id)].sort_values("name").reset_index(drop=True)
S["map_label"] = [chr(65 + i) for i in range(len(S))]
trans = Transformer.from_crs(4326, 32612, always_xy=True)
S["x"], S["y"] = trans.transform(S.lon.to_numpy(), S.lat.to_numpy())
assert len(G) == len(C) == 23 and len(S) == 10 and len(W) == 69
assert set(G.target_id) == set(C.target_id)
assert np.allclose(W.groupby("target_id").weight.sum(), 1)
S.to_csv(R / "stations-plotted.csv", index=False)
C.to_csv(R / "glaciers-plotted.csv", index=False)
with rasterio.open(paths[5]) as f:
    mask = (f.read(1) > 0).astype("uint8")
    geoms = [
        shape(g) for g, v in shapes(mask, mask=mask.astype(bool), transform=f.transform) if v == 1
    ]
    lake = gpd.GeoDataFrame(geometry=geoms, crs=f.crs).to_crs(32612)
lake_area = lake.area.sum() / 1e6
lake.geometry = lake.geometry.simplify(100, preserve_topology=True)
lake.to_file(R / "lake-highstand-outline.geojson", driver="GeoJSON")


def kms(g):
    g = g.copy()
    g.geometry = g.geometry.map(lambda x: scale(x, xfact=0.001, yfact=0.001, origin=(0, 0)))
    return g


lake_km = kms(lake)
glaciers = kms(G)
from plot_style import face, font_paths

plt.rcParams.update(
    {
        "font.family": face,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "text.color": "#263238",
    }
)
cmap = LinearSegmentedColormap.from_list(
    "relief", ["#ebeee2", "#dce0cb", "#d9d1b6", "#c4b499", "#b4a591", "#ded9d1", "#faf9f6"]
)
norm = Normalize(1000, 4200)


def terrain(ax, path, box):
    with rasterio.open(path) as f:
        a = f.read(1).astype(float)
        bb = f.bounds
        dx, dy = f.res
    assert np.isfinite(a).all()
    rgb = LightSource(315, 45).shade(
        a, cmap=cmap, norm=norm, vert_exag=1.3, dx=dx, dy=dy, blend_mode="soft"
    )
    rgb[..., :3] = 0.86 * rgb[..., :3] + 0.14
    ax.imshow(
        rgb,
        extent=[bb.left / 1000, bb.right / 1000, bb.bottom / 1000, bb.top / 1000],
        origin="upper",
        rasterized=True,
    )
    ax.set(xlim=box[:2], ylim=box[2:], aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])


def graticule(ax, box, lons, lats):
    for lon in lons:
        lt = np.linspace(37, 44, 501)
        xx, yy = trans.transform(np.full_like(lt, lon), lt)
        xx /= 1000
        yy /= 1000
        ax.plot(xx, yy, color="white", lw=0.4, alpha=0.7, zorder=2)
        x = np.interp(box[2], yy, xx)
        if box[0] + 3 < x < box[1] - 3:
            ax.text(
                x,
                box[2] - 0.014 * (box[3] - box[2]),
                f"{abs(lon):g}°W",
                ha="center",
                va="top",
                fontsize=7,
                clip_on=False,
            )
    for lat in lats:
        ln = np.linspace(-116, -108, 501)
        xx, yy = trans.transform(ln, np.full_like(ln, lat))
        xx /= 1000
        yy /= 1000
        ax.plot(xx, yy, color="white", lw=0.4, alpha=0.7, zorder=2)
        y = np.interp(box[0], xx, yy)
        if box[2] + 2 < y < box[3] - 2:
            ax.text(
                box[0] - 0.012 * (box[1] - box[0]),
                y,
                f"{lat:g}°N",
                ha="right",
                va="center",
                fontsize=7,
                clip_on=False,
            )


def scale_bar(ax, x, y, length):
    h = length * 0.025
    for j, color in enumerate(["#253137", "white"]):
        ax.add_patch(
            Rectangle(
                (x + j * length / 2, y),
                length / 2,
                h,
                facecolor=color,
                edgecolor="#253137",
                lw=0.6,
                zorder=15,
            )
        )
    for j, label in [(0, "0"), (1, f"{length:g} km")]:
        ax.text(x + j * length, y - h * 0.7, label, ha="center", va="top", fontsize=7, zorder=16)


def north(ax, x, y, height):
    ax.annotate(
        "N",
        xy=(x, y + height),
        xytext=(x, y),
        ha="center",
        va="center",
        fontsize=9,
        weight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#263238"),
        zorder=15,
    )


blue = "#145b70"
orange = "#b44d18"
fig = plt.figure(figsize=(7.5, 9.2))
ax = fig.add_axes([0.085, 0.46, 0.405, 0.49])
ax.set_anchor("N")
detail = fig.add_axes([0.085, 0.055, 0.88, 0.30])
box = [205, 635, 4175, 4730]
db = [470, 622, 4485, 4550]
terrain(ax, paths[4], box)
graticule(ax, box, [-114, -113, -112, -111, -110], [38, 39, 40, 41, 42])
lake_km.plot(ax=ax, facecolor="#c0e2ea", edgecolor="#3d8298", linewidth=0.45, zorder=4)
ax.scatter(C.x / 1000, C.y / 1000, s=7, color=blue, edgecolor="white", linewidth=0.25, zorder=7)
ax.scatter(
    S.x / 1000,
    S.y / 1000,
    s=13,
    marker="^",
    color=orange,
    edgecolor="white",
    linewidth=0.3,
    zorder=8,
)
ax.add_patch(
    Rectangle(
        (db[0], db[2]), db[1] - db[0], db[3] - db[2], fill=False, ec="#263238", lw=0.9, zorder=9
    )
)
ax.text(
    330, 4475, "Lake\nBonneville", ha="center", va="center", fontsize=12, color="#286279", zorder=20
)
ax.text(330, 4435, "Bonneville highstand", ha="center", fontsize=7, color="#286279", zorder=20)
ax.text(
    548,
    4563,
    "Uinta Mountains",
    ha="center",
    fontsize=7,
    zorder=20,
    color="#263238",
    path_effects=[pe.withStroke(linewidth=2, foreground="white")],
)
ax.text(
    435,
    4400,
    "Wasatch Range",
    rotation=80,
    fontsize=7,
    zorder=20,
    color="#4d5149",
    ha="center",
    path_effects=[pe.withStroke(linewidth=2, foreground="white")],
)
scale_bar(ax, 245, 4220, 100)
north(ax, 595, 4655, 33)
ax.set_title("a  Lake Bonneville and study area", loc="left", fontsize=9, pad=7)
terrain(detail, paths[6], db)
graticule(detail, db, [-111, -110.5, -110], [40.6, 40.8, 41])
glaciers.plot(ax=detail, facecolor="#7eb8c1", edgecolor=blue, linewidth=0.65, alpha=0.75, zorder=4)
detail.scatter(
    C.x / 1000, C.y / 1000, s=12, color=blue, edgecolor="white", linewidth=0.35, zorder=6
)
detail.scatter(
    S.x / 1000,
    S.y / 1000,
    s=35,
    marker="^",
    color=orange,
    edgecolor="white",
    linewidth=0.6,
    zorder=7,
)
gpos = {
    20: (475, 4500),
    21: (481, 4495),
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
spos = {
    "A": (533, 4541),
    "B": (583, 4509),
    "C": (536, 4518),
    "D": (509, 4511),
    "E": (546, 4540),
    "F": (569, 4538),
    "G": (516, 4530),
    "H": (580, 4524),
    "I": (540, 4538),
    "J": (506, 4496),
}
for r in C.itertuples():
    detail.annotate(
        str(r.target_id),
        (r.x / 1000, r.y / 1000),
        xytext=gpos[r.target_id],
        textcoords="data",
        fontsize=7.4,
        weight="bold",
        color=blue,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=.10", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-", color=blue, lw=0.45),
        zorder=10,
    )
for r in S.itertuples():
    detail.annotate(
        r.map_label,
        (r.x / 1000, r.y / 1000),
        xytext=spos[r.map_label],
        textcoords="data",
        fontsize=8,
        weight="bold",
        color=orange,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=.10", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-", color=orange, lw=0.5),
        zorder=11,
    )
scale_bar(detail, 590, 4490, 20)
north(detail, 615, 4536, 7)
detail.set_title("b  Glacier targets and temperature stations", loc="left", fontsize=9, pad=7)
ax.text(db[0] + 5, db[3] - 12, "b", fontsize=9, weight="bold", zorder=20)
ax.set_xlabel("")
ax.set_ylabel("")
detail.set_xlabel("")
detail.set_ylabel("")
# Shared terrain color scale and concise symbol legend.
cax = fig.add_axes([0.11, 0.483, 0.35, 0.012])
fig.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=cmap),
    cax=cax,
    orientation="horizontal",
    ticks=[1000, 2000, 3000, 4000],
    label="Modern elevation (m)",
)
cax.tick_params(labelsize=7)
leg = fig.add_axes([0.085, 0.385, 0.405, 0.06])
leg.axis("off")
leg.legend(
    handles=[
        Patch(facecolor="#c0e2ea", edgecolor="#3d8298", label="Lake Bonneville highstand"),
        Patch(facecolor="#7eb8c1", edgecolor=blue, label="Reconstructed glacier extent"),
        Line2D(
            [], [], marker="o", ls="", color=blue, markersize=4, label="Glacier target location"
        ),
        Line2D(
            [],
            [],
            marker="^",
            ls="",
            color=orange,
            markersize=5,
            label="Contributing SNOTEL station",
        ),
    ],
    loc="upper left",
    frameon=False,
    fontsize=7,
    ncol=1,
    handlelength=1.4,
    labelspacing=0.3,
)
key = fig.add_axes([0.535, 0.42, 0.44, 0.53])
key.axis("off")
key.text(0, 0.97, "Glacier targets", fontsize=9, weight="bold", va="top")
for i, r in enumerate(C.itertuples()):
    col = i // 12
    row = i % 12
    key.text(
        col * 0.51,
        0.90 - row * 0.043,
        f"{r.target_id:>2}  {r.name}",
        fontsize=7.0,
        va="top",
        color=blue,
    )
key.text(0, 0.34, "Temperature stations", fontsize=9, weight="bold", va="top")
for i, r in enumerate(S.itertuples()):
    col = i // 5
    row = i % 5
    key.text(
        col * 0.50,
        0.26 - row * 0.048,
        f"{r.map_label}  {r.name}",
        fontsize=7.0,
        va="top",
        color=orange,
    )
# The original PDF had these two labels added after plotting. Keep the text
# searchable on top of a white halo at the documented UTM coordinates in km.
for x, y, text in [(489.3, 4534.0, "Upper Weber Basin"), (577.0, 4544.2, "North flank")]:
    style = dict(ha="center", va="center", fontsize=10.4, fontweight="bold", color="#263238")
    detail.text(
        x,
        y,
        text,
        **style,
        zorder=24,
        path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
    )
    detail.text(x, y, text, **style, zorder=25)

fig.canvas.draw()
resolved = set()
for t in fig.findobj(Text):
    if t.get_text():
        resolved.add(fm.findfont(t.get_fontproperties(), fallback_to_default=False))
assert resolved.issubset(set(font_paths))
for ext in ["pdf"]:
    fig.savefig(R / f"figure1_location.{ext}", dpi=400 if ext == "png" else 300, facecolor="white")
reader = PdfReader(R / "figure1_location.pdf")
pdf_fonts = []
for page in reader.pages:
    for ref in page["/Resources"].get("/Font", {}).values():
        pdf_fonts.append(str(ref.get_object().get("/BaseFont")))
assert all(face.replace(" ", "") in f for f in pdf_fonts), pdf_fonts
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items())
(R / "provenance.json").write_text(
    json.dumps(
        dict(
            glaciers=23,
            contributing_stations=10,
            temperature_links=69,
            lake_raw_area_km2=lake_area,
            lake_outline="Positive-depth mask of archived Chen and Maloof (2017) Bonneville-stage raster, vectorized and simplified by 100 m; not a Provo-stage shoreline.",
            projection="EPSG:32612; axes in projected km with geographic graticules; north arrows indicate grid north.",
            font_files=sorted(Path(p).name for p in resolved),
            PDF_fonts=pdf_fonts,
            inputs_sha256={Path(p).relative_to(B).as_posix(): h for p, h in hashes.items()},
            inputs_unchanged=True,
        ),
        indent=2,
    )
)
print(
    json.dumps(
        dict(glaciers=23, stations=10, PDF_fonts=pdf_fonts, lake_area_km2=lake_area), indent=2
    )
)
