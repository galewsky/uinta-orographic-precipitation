"""Day-weighted available temperatures and station sharing. No invented values for unavailable months."""

import numpy as np
import pandas as pd
from core import cat

from paths import REVIEW as R
from paths import B
from refit import T

s = pd.read_csv(B / "publication-figures/figure1-location/stations-plotted.csv")
wt = (
    pd.read_csv(B / "uniform-precipitation-western-v1/inputs/temperature-weights.csv")
    .query("case=='g6.5_c9.3_a1.0'")
    .pivot(index="target_id", columns="station_id", values="weight")
    .fillna(0.0)
)
wt = wt.loc[cat.target_id, sorted(s.id)].copy()
np.testing.assert_allclose(wt.sum(axis=1), 1.0)
station_months = (
    pd.read_csv(B / "mountain-constraints-v1/inputs/station-monthly.csv")
    .pivot(index="id", columns="month", values="T_C")
    .loc[wt.columns]
)
z0 = s.set_index("id").loc[wt.columns].elevation_m.to_numpy()
np.testing.assert_allclose(
    wt.values @ (station_months.values + 0.0065 * (z0[:, None] - 3000)) - 9.3, T, atol=0.001
)
print(
    "weights",
    wt.shape,
    "shared sets N/W",
    *(
        len(set([tuple(np.array(wt.columns)[r > 0]) for r in q]))
        for q in (wt.values[:15], wt.values[15:])
    ),
)
print(wt.iloc[15:].round(2))
wt.to_csv(R / "station_weights.csv")
rows = []
for row in s.itertuples():
    a = pd.read_csv(
        B / f"mountain-constraints-v1/sources/station-{row.id}-monthly.csv", comment="#"
    )
    t = pd.to_datetime(a.Date, format="%b %Y")
    x = (pd.to_numeric(a.iloc[:, 1], errors="coerce") - 32) / 1.8
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

    def summary(year):
        q = x[t.dt.year >= year].groupby(t.dt.month).agg(["mean", "count"])
        return (
            np.average(q["mean"], weights=days),
            np.average(q["mean"].iloc[5:8], weights=days[5:8]),
            q["count"].min(),
            q["count"].sum(),
        )

    m, j, n, nn = summary(2011)
    lm, lj, ln, lnn = summary(1991)
    np.testing.assert_allclose([row.MAT_C, row.JJA_C], [m, j])
    rows.append(
        dict(
            id=row.id,
            name=row.name,
            status=row.bias_status,
            months=nn,
            min_1991=ln,
            total_1991=lnn,
            delta_annual=m - lm,
            delta_JJA=j - lj,
        )
    )
out = pd.DataFrame(rows)
out.to_csv(R / "stations.csv", index=False)
print(out.round(3).to_string(index=False))
print(out.query("min_1991>=24")[["delta_annual", "delta_JJA"]].describe())
