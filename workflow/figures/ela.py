"""Figure 2. Sitewise ELA predictions."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from paths import FIG, OUT

matplotlib.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.text import Text

R = OUT

from plot_style import face, font_paths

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
    for ext in ["pdf"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=600)
    fig.savefig(FIG / f"{name}-preview.png", dpi=170)
    plt.close(fig)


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
fig, axes = plt.subplots(1, 2, figsize=(7.6, 6.3), sharey=True)
fig.subplots_adjust(left=0.275, right=0.99, top=0.905, bottom=0.121, wspace=0.084)
y = np.arange(len(sites))
assert (sites.group[:8] == "western8").all()
for j, (ax, case) in enumerate(zip(axes, ["9.3", "5"])):
    for i in y[::2]:
        ax.axhspan(i - 0.5, i + 0.5, color="#eef3f4", lw=0, zorder=0)
    ax.axhline(7.5, color="#7e9699", lw=0.75)
    ax.grid(axis="x", color="#cbd7db", lw=0.4)
    ax.set_axisbelow(True)
    ax.set(ylim=(22.5, -0.5), xlim=(2290, 3420), xticks=np.arange(2400, 3401, 200))
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.35)
    ax.set_yticks(y, [f"{r.target_id}  {r.name}" for r in sites.itertuples()])
    ax.set_title(f"{'ab'[j]}   {float(case):.1f} K cooling", fontweight="bold", pad=7, loc="left")
    obs = ax.scatter(
        sites.ELA_m,
        y,
        s=10,
        marker="D",
        color=ink,
        label="Reconstructed ELA (THAR = 0.40)",
        zorder=5,
    )
    handles = [obs]
    errors = []
    for k, lab, col, marker, shift in [
        ("uniform", "Uniform", orange, "s", -0.28),
        ("orographic", "Orographic + background", teal, "o", 0.28),
    ]:
        a, m, b = [sites[f"{k}_{case}_{key}"] for key in ["lo", "mid", "hi"]]
        assert a.min() > 2290 and b.max() < 3420
        handles.append(
            ax.errorbar(
                m,
                y + shift,
                xerr=[m - a, b - m],
                color=col,
                fmt=marker,
                ms=2.9,
                lw=0.9,
                capsize=1,
                mew=0.6,
                zorder=3,
                label=lab,
            )
        )
        errors.append(np.mean((m - sites.ELA_m) ** 2) ** 0.5)
    ax.set_xlabel("Equilibrium-line altitude (m)")
    ax.text(
        0.5,
        -0.118,
        f"RMSE     {errors[0]:.0f} m uniform   /   {errors[1]:.0f} m orographic",
        transform=ax.transAxes,
        ha="center",
        fontsize=7.25,
    )
for pos, lab in [(3.5, "Upper Weber"), (15, "North flank")]:
    axes[0].text(
        -0.667,
        pos,
        lab,
        transform=axes[0].get_yaxis_transform(),
        rotation=90,
        fontsize=8,
        weight="bold",
        va="center",
        ha="center",
    )
fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.998),
    frameon=False,
    ncol=3,
    fontsize=8,
)
save(fig, "figure2_ela")
