"""Empirical joint MPI inflow prior and admissible saturated SB states."""

import numpy as np
import pandas as pd

from paths import B
from thermo import primary, rho_s


def read_profiles(path):
    # Parse the archived Celsius values with Python's correctly rounded float.
    # A one-bit difference at a 2.5 K bin edge can change Figure 4 membership.
    return pd.read_csv(path, converters={"T_lowest_C": float})


def reference():
    g = read_profiles(B / "thermodynamic-inversion-v1/gcm-profiles.csv.gz")
    # Select by grid center before estimating any weights or activity counts.
    g = g[g.lon.isin([-120.0, -118.125, -116.25]) & g.lat.between(38, 44)].copy()
    assert g.groupby("winter_start").ngroups == 10
    assert g.groupby(["lat", "lon"]).ngroups == 12
    assert g.groupby(["winter_start", "date"]).size().eq(12).all()
    return g


def profiles():
    g = reference()
    g["area"] = np.cos(np.deg2rad(g.lat))
    counts = g.groupby("winter_start").apply(
        lambda x: x.area[x.humid_inflow].sum() / x.drop_duplicates(["lat", "lon"]).area.sum(),
        include_groups=False,
    )
    g = g[g.humid_inflow].copy()
    g["days"] = g.winter_start.map(counts)
    g["weight"] = g.area / g.groupby("winter_start").area.transform("sum") / len(counts)
    temp = g.T_lowest_C.to_numpy() + 273.15
    g["h0"] = g.TCWV_mm / rho_s(temp)
    # Solve for the smallest stable H for each reference temperature.
    lo, hi = np.full(len(g), 500.0), np.full(len(g), 6000.0)
    for _ in range(22):
        mid = (lo + hi) / 2
        stable = primary(temp, mid)["N2"] >= 0.0002**2
        lo, hi = np.where(stable, lo, mid), np.where(stable, mid, hi)
    g["hmin"] = hi
    g = g[g.T_lowest_C.between(-30, 10) & g.speed.between(2, 30)].copy()
    return g
