"""Compare daily precipitation over the Uinta cell during the ten profile seasons."""

import netCDF4 as nc
import numpy as np
import pandas as pd

from paths import OUT as out
from paths import B as base

sites = pd.read_csv(base / "bayesian-sb-western-v1/inputs/targets.csv")
source = base / "gcm-precipitation-v1/pr_Amon_MPI-ESM1-2-LR_lgm_r1i1p1f1_gn_185001-186912.nc"
with nc.Dataset(source) as ds:

    def index(values, name):
        bounds = ds[name + "_bnds"][:]
        return np.flatnonzero((bounds[:, 0] <= values.min()) & (bounds[:, 1] > values.max())).item()

    j = index(sites.lat, "lat")
    i = index(sites.lon % 360, "lon")
    time = ds["time"]
    dates = nc.num2date(time[:], time.units, time.calendar)
    days = np.diff(ds[time.bounds][:], axis=1).ravel()
    assert ds["pr"].units == "kg m-2 s-1"
    mm = np.array(ds["pr"][:, j, i], dtype=float) * 86400 * days
    print("Uinta cell", ds["lat"][j], ds["lon"][i] - 360)
monthly = pd.DataFrame(
    dict(month=[d.month for d in dates], year=[d.year for d in dates], days=days, mm=mm)
)
monthly["winter"] = monthly.year - (monthly.month <= 4).astype(int)
p = monthly[monthly.winter.between(1850, 1859) & ~monthly.month.between(5, 9)]
assert len(p) == 70 and p.days.sum() == 2123
p.to_csv(out / "uinta_monthly.csv", index=False)
by_group = p.groupby(p.month.isin([12, 1, 2]))[["days", "mm"]].sum()
print(by_group)
print(by_group.mm / by_group.days)
print(by_group.iloc[1] / by_group.sum())
