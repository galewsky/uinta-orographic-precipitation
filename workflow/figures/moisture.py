"""Figure 4 and Figures S1 to S3."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from paths import FIG, OUT, REVIEW, B

matplotlib.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.text import Text

R = OUT
from plot_style import cache, face, font_paths

plt.rcParams.update(
    {
        "font.family": face,
        "font.sans-serif": [face],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "text.usetex": False,
    }
)
assert fm.findfont(fm.FontProperties(family=face), fallback_to_default=False) in font_paths
audits = {}


def save(fig, name):
    fig.canvas.draw()
    resolved = set()
    for t in fig.findobj(Text):
        if not t.get_text():
            continue
        path = fm.findfont(t.get_fontproperties(), fallback_to_default=False)
        assert path in font_paths, (t.get_text(), path)
        resolved.add(Path(path).name)
    audits[name] = sorted(resolved)
    fig.savefig(FIG / f"{name}.pdf", dpi=600)
    fig.savefig(cache / f"{name}.png", dpi=140)
    plt.close(fig)


from matplotlib.ticker import NullFormatter, PercentFormatter

q = R
sites = pd.read_csv(R / "sites.csv")
fits = pd.read_csv(q / "fits.csv")
ink = "#1e313a"
teal = "#007c83"
berry = "#8b4476"
orange = "#bd531c"
slate = "#536279"
plt.rcParams.update(
    {"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink}
)
# Atmospheric diagnostics from the same water-constrained posterior draws.
C = pd.read_csv(B / "manuscript/reproducibility/four_case/columns.csv.gz")
g = np.load(B / "gcm-informed-west12-v1/gcm-threshold-grid.npz")
weights = np.load(q / "weights-THAR.npy")
v = C.actual_median.notna().values
ratio = (C.TCWV_mm / C.actual_median).values[v]
metrics = pd.read_csv(q / "water.csv")
fig = plt.figure(figsize=(7.6, 8.24))
axes = [
    fig.add_axes(r)
    for r in [
        [0.082, 0.695, 0.415, 0.246],
        [0.564, 0.695, 0.415, 0.246],
        [0.082, 0.397, 0.897, 0.197],
    ]
]
for j, (ax, c, tint) in enumerate(zip(axes, ["9.3", "5"], [teal, berry])):
    p = np.load(R / f"posterior-{c}.npz")
    ix = p["ix"]
    ix = ix[v[ix]]
    ax.scatter(
        C.T_C.values[ix], C.TCWV_mm.values[ix], color=tint, alpha=0.18, s=5, lw=0, rasterized=True
    )
    ax.set_title(f"{'ab'[j]}   {float(c):.1f} K cooling", loc="left", fontweight="bold", pad=8)
    for values, label, ls in zip(
        g["thresholds"].T[:2], ["GCM median", "GCM 95th percentile"], ["-", "--"]
    ):
        ax.plot(g["T_C"], values, color=orange, ls=ls, label=label, lw=1.25)
    ax.set(
        yscale="log",
        xlim=(-21, 10.55),
        ylim=(1, 60),
        xlabel="Incoming air temperature (°C)",
        xticks=np.arange(-20, 11, 5),
    )
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", lw=0.5, color="#dae3e6")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.25, fontsize=7.4)
    ax.text(
        0.96,
        0.055,
        "Median  {:.1f} mm".format(metrics.TCWV_mid.iloc[j + 1]),
        transform=ax.transAxes,
        ha="right",
        color=tint,
        weight="bold",
    )
axes[0].set_ylabel("Column water vapor (mm)")
ax = axes[2]
bins = np.arange(0, 4.81, 0.15)
for i, (label, col, ls) in enumerate(
    [
        ("Before fitting the ELAs", slate, "--"),
        ("9.3 K cooling", teal, "-"),
        ("5.0 K cooling", berry, "-"),
    ]
):
    w = weights[i, v]
    hist = np.histogram(ratio, bins=bins, weights=w / w.sum())[0]
    np.testing.assert_allclose(hist.sum(), 1)
    ax.stairs(
        hist,
        bins,
        color=col,
        ls=ls,
        lw=1.3,
        label=f"{label}   ({metrics.relative_mid.iloc[i]:.2f}×)",
    )
    if i:
        ax.stairs(hist, bins, color=col, fill=True, alpha=0.095)
ax.set_title(
    "c   Water vapor relative to GCM profiles at similar temperatures",
    loc="left",
    fontweight="bold",
    pad=7,
)
ax.axvline(1, color=orange, ls=":", lw=1.3)
ax.text(0.97, 0.154, "GCM median", ha="right", fontsize=7.5, color=orange)
ax.set(
    ylim=(0, 0.175),
    xlim=(0, 4.8),
    yticks=[0, 0.05, 0.1, 0.15],
    xlabel="Column water vapor / temperature-matched GCM median",
    ylabel="Probability per bin",
)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis="y", lw=0.5, color="#dae3e6")
ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False, fontsize=8)
# Incoming water in mm at successive steps. The first row describes the original area-weighted sample.
from matplotlib.patches import Rectangle
from pyproj import Transformer

gcm = pd.read_csv(
    B / "thermodynamic-inversion-v1/gcm-profiles.csv.gz",
    usecols=["lon", "lat", "humid_inflow", "TCWV_mm"],
)
raw = gcm[gcm.lon.isin([-120.0, -118.125, -116.25]) & gcm.lat.between(38, 44) & gcm.humid_inflow]
assert len(raw) == 7773
pts = raw[["lon", "lat"]].drop_duplicates()
stages = pd.read_csv(REVIEW / "stages.csv", index_col=0).loc[
    ["initial", "stable", "budget", "cold", "warm"], ["W_05", "W", "W_95"]
]
locs = pd.read_csv(B / "glaciers.csv", index_col=0).loc[sites.target_id]
np.testing.assert_allclose(locs.reference, sites.ELA_m)
raw = raw.sort_values("TCWV_mm")
area = np.cos(np.deg2rad(raw.lat))
v0 = np.interp([0.05, 0.5, 0.95], (area.cumsum() - 0.5 * area) / area.sum(), raw.TCWV_mm)
np.testing.assert_allclose(v0.round(2), [3.06, 6.05, 10.72])
print("GCM, 7773", v0)
allst = np.vstack([v0, stages.values])
ax = fig.add_axes([0.293, 0.069, 0.606, 0.205])
fig.text(
    0.082,
    0.308,
    "d   How the estimate of column water vapor changes",
    ha="left",
    va="bottom",
    fontsize=9,
    weight="bold",
)
fig.text(0.978, 0.308, "Median and central 90%", ha="right", fontsize=7.8, va="bottom", color=slate)
labels = [
    "Original GCM sample",
    "Allow moisture to vary",
    "Require stable, saturated flow",
    "Apply the water budget",
    "Fit ELAs with 9.3 K cooling",
    "Fit ELAs with 5.0 K cooling",
]
for j, ((lo, mid, hi), col, label) in enumerate(
    zip(allst, [orange, slate, slate, slate, teal, berry], labels)
):
    if j % 2 == 0:
        ax.axhspan(j - 0.5, j + 0.5, color="#f2f6f7", lw=0)
    ax.hlines(j, lo, hi, color=col, lw=1.4)
    ax.plot([lo, hi], [j, j], "|", ms=5, mew=0.9, color=col)
    ax.plot(mid, j, "o", ms=6, mew=0.7, mec="white", mfc=col)
    ax.text(
        -0.025,
        j,
        label,
        ha="right",
        va="center",
        transform=ax.get_yaxis_transform(),
        fontsize=8,
        color=ink,
    )
    ax.text(
        1.138,
        j,
        f"{mid:.2f} mm",
        ha="right",
        va="center",
        transform=ax.get_yaxis_transform(),
        fontsize=8,
        color=col,
        weight="bold",
    )
ax.axhline(3.5, color="#9bb1ba", lw=0.6)
ax.set(
    xlim=(0, 30),
    xticks=np.arange(0, 31, 5),
    yticks=[],
    ylim=(5.5, -0.5),
    xlabel="Column water vapor (mm)",
)
ax.grid(axis="x", color="#cbd7db", lw=0.4)
ax.set_axisbelow(True)
save(fig, "figure4_moisture")

# Atmospheric sampling, with the lake boundary used in Figure 1 and the budget grid for flow from due west.
geo = json.load(open(FIG / "lake-highstand-outline.geojson"))
assert len(pts) == 12 and geo["crs"]["properties"]["name"].endswith("32612")
ll = Transformer.from_crs(32612, 4326, always_xy=True)
fig = plt.figure(figsize=(7.40, 2.72))
ax = fig.add_axes([0.061, 0.128, 0.504, 0.75])
ax.set_title("a   Sampling west of Lake Bonneville", loc="left", fontweight="bold", pad=7)
ax.set(xlim=(-120.8, -108.5), ylim=(37.55, 44.46))
ax.set_xticks([-120, -118, -116, -114, -112, -110], [f"{i}°W" for i in range(120, 109, -2)])
ax.set_yticks([38, 40, 42, 44], [f"{i}°N" for i in (38, 40, 42, 44)])
ax.set_aspect(1 / np.cos(np.deg2rad(41)), adjustable="box")
ax.grid(lw=0.45, color="#d7e3e6")
ax.set_axisbelow(True)
for f in geo["features"]:
    gg = f["geometry"]
    coords = gg["coordinates"]
    if gg["type"] == "Polygon":
        coords = [coords]
    for poly in coords:
        for ringid, ring in enumerate(poly):
            x, y = ll.transform(*np.array(ring).T)
            ax.fill(x, y, fc="#77adc4" if ringid == 0 else "#fff", ec="#52869c", lw=0.31, zorder=3)
ax.scatter(pts.lon, pts.lat, s=28, lw=0.7, ec="white", color=teal, zorder=5)
ax.text(-118.1, 42.91, "GCM grid points", ha="center", fontsize=8, color=teal, weight="bold")
ax.text(
    -112.9,
    43.12,
    "Lake Bonneville",
    fontsize=7.85,
    va="center",
    ha="center",
    weight="bold",
    color="#34637d",
)
ax.annotate(
    "",
    xy=(-112.55, 42.08),
    xytext=(-112.88, 42.94),
    arrowprops=dict(arrowstyle="-", lw=0.65, color="#34637d"),
)
x0, y0 = 546, 4524
q = np.linspace(-80, 80, 65)
x = np.r_[q, 80 + 0 * q, -q, -80 + 0 * q]
y = np.r_[-80 + 0 * q, q, 80 + 0 * q, -q]
ax.fill(*ll.transform((x0 + x) * 1000, (y0 + y) * 1000), ec=orange, fc="#fcebdc", lw=1.05, zorder=4)
ax.scatter(*ll.transform(locs.x, locs.y), c=ink, s=2, lw=0, zorder=5)
ax.text(-110.41, 39.54, "Uintas", ha="center", fontsize=7.75, color=orange, weight="bold")
ax.annotate(
    "",
    xy=(-114.11, 40.83),
    xytext=(-116.06, 40.83),
    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=slate),
)
ax.text(-115.15, 41.12, "Westerlies", va="bottom", ha="center", fontsize=6.9, color=slate)
for key in ["right", "top"]:
    ax.spines[key].set_visible(True)
ax = fig.add_axes([0.64, 0.128, 0.33, 0.75])
ax.set_title("b   Water budget over the Uintas", fontweight="bold", pad=7, loc="center")
ax.set_aspect("equal")
ax.set(xlim=(-0.5 + 466, 626.5), ylim=(4443.5, 4604.5), xticks=[], yticks=[])
for sp in ax.spines.values():
    sp.set_visible(False)
for i in range(16):
    ax.add_patch(
        Rectangle(
            (466, 4444 + 10 * i),
            160,
            10,
            facecolor=("#f5e7d9" if i % 2 == 0 else "#fffaf5"),
            edgecolor="#cfa185",
            lw=0.33,
        )
    )
ax.add_patch(Rectangle((466, 4444), 160, 160, ec=orange, fc="none", lw=1.35))
ax.annotate(
    "", xy=(614, 4579), xytext=(478, 4579), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=slate)
)
ax.text(546, 4584, "Wind from the west", ha="center", va="bottom", fontsize=7.5, color=slate)
ax.scatter(locs.x / 1000, locs.y / 1000, c=ink, ec="white", lw=0.4, zorder=4, s=13)
ax.text(497, 4489, "Upper Weber", ha="center", va="center", fontsize=7.55, weight="bold")
ax.text(579, 4549, "North flank", ha="center", va="center", fontsize=7.55, weight="bold")
ax.text(546, 4439, "160 km", ha="center", va="top", fontsize=7.5)
ax.text(460, 4524, "160 km", rotation=90, va="center", ha="center", fontsize=7.5)
ax.annotate(
    "", xy=(609, 4491), xytext=(609, 4461), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ink)
)
ax.text(609, 4459, "N", ha="center", va="top", fontsize=7.3)
save(fig, "figureS1_sampling")

# Common vertical reference for two sets of published ELA estimates.
fig = plt.figure(figsize=(7.48, 6.16))
ax = fig.add_axes([0.272, 0.096, 0.707, 0.797])
yy = np.arange(23)
for j in yy[::2]:
    ax.axhspan(j - 0.5, j + 0.5, color="#eef3f4", lw=0, zorder=0)
ax.axhline(7.5, color="#7e9699", lw=0.75)
ax.grid(axis="x", color="#cbd7db", lw=0.4)
ax.set_axisbelow(True)
ax.set(ylim=(22.5, -0.5), xlim=(2150, 3830), xticks=np.arange(2200, 3801, 200))
ax.tick_params(axis="y", length=0, pad=4, labelsize=7.6)
ax.set_yticks(yy, [f"{id}  {r['name']}" for id, r in locs.iterrows()])
a = ax.hlines(yy, locs.toe, locs["head"], lw=1.8, color="#adbdc4", label="Toe to headwall")
ax.plot(
    [locs.toe.values, locs["head"].values], np.array([yy, yy]), "|", color="#8599a0", mew=0.7, ms=5
)
b = ax.scatter(
    locs.reference, yy - 0.085, s=20, marker="D", color=ink, label="Toe-to-headwall ratio", zorder=4
)
c = ax.scatter(
    locs.AAR,
    yy + 0.085,
    s=25,
    marker="o",
    fc="white",
    ec=teal,
    lw=1.3,
    label="Accumulation-area ratio",
    zorder=5,
)
ax.set_xlabel("Elevation (m)")
for pos, lab in [(3.5, "Upper Weber"), (15, "North flank")]:
    ax.text(
        -0.355,
        pos,
        lab,
        transform=ax.get_yaxis_transform(),
        rotation=90,
        fontsize=8,
        weight="bold",
        va="center",
        ha="center",
    )
fig.legend(
    handles=[a, b, c],
    loc="upper center",
    bbox_to_anchor=(0.54, 0.993),
    frameon=False,
    ncol=3,
    fontsize=8.5,
)
save(fig, "figureS2_reconstruction")

# Duration and water vapor use matched draws, including repetitions.
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.54), sharex=True, sharey=True)
fig.subplots_adjust(left=0.088, right=0.977, bottom=0.157, top=0.892, wspace=0.095)
for j, (ax, c, color) in enumerate(zip(axs, ["9.3", "5"], [teal, berry])):
    p = np.load(R / f"posterior-{c}.npz")
    W = C.TCWV_mm.values[p["ix"]]
    D = p["days"]
    assert len(W) == len(D) == 8192 and (D > 0).all() and D.max() < 215 and W.max() < 50
    print(
        "D W",
        c,
        np.percentile(D, [0, 5, 50, 95, 100]),
        np.percentile(W, [0, 5, 50, 95, 100]),
        pd.Series(D).corr(pd.Series(W), method="spearman"),
    )
    ax.scatter(D, W, color=color, alpha=0.17, s=6, lw=0, rasterized=True)
    ax.set(
        xlim=(0, 215), ylim=(0, 50), xticks=[0, 50, 100, 150, 200], xlabel="Active days per winter"
    )
    ax.set_title(f"{'ab'[j]}   {float(c):.1f} K cooling", loc="left", fontweight="bold", pad=8)
    ax.grid(lw=0.42, color="#d7e3e6")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)
axs[0].set_ylabel("Column water vapor (mm)")
save(fig, "figureS3_duration")
print(audits)
