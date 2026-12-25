"""A diagnostic reference at the paired GCM temperatures, before any Smith–Barstad lapse-rate change."""

import numpy as np
import pandas as pd

from invert import prior
from lake import crossing_hours, evaporated_mm, required_flux
from paths import OUT, REVIEW, B, S
from refit import quant


def reference_columns():
    # Evaluate the archived native-pressure saturation comparison independently.
    # The mass of each layer is dp/g. Specific humidity is r/(1+r).
    profiles = pd.read_csv(S / "profiles.csv")
    estimates = []
    for start in range(1850, 1860):

        def subset(var):
            return np.load(
                B
                / "gcm-seasonal-capacity-v1/inputs"
                / f"MPI-CFday-{var}-winter{start}-{start + 1}.npz"
            )

        with subset("hus") as meta, subset("ps") as ps, subset("ta") as ta:
            y = profiles.loc[profiles.winter_start == start]

            def index(key, values):
                coord = meta[key]
                ids = np.abs(values.to_numpy()[:, None] - coord).argmin(1)
                np.testing.assert_allclose(coord[ids], values, rtol=0, atol=1e-6)
                return ids

            i, j, k = index("time", y.model_time), index("lat", y.lat), index("lon", y.lon + 360)
            t = ta["values"][i, :, j, k].astype(float)
            q = meta["values"][i, :, j, k].astype(float)
            pressure = ps["values"][i, j, k].astype(float)[:, None]
            p = meta["ap"] + meta["b"] * pressure
            bounds = meta["ap_bnds"] + meta["b_bnds"] * pressure[:, :, None]
            dm = abs(bounds[:, :, 1] - bounds[:, :, 0]) / 9.80665
            tc = t - 273.15
            es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
            ratio = 0.622 * es / (p - es)
            qs = np.where(p >= 10000.0, ratio / (1 + ratio), q)
            np.testing.assert_allclose(y.TCWV_mm, (q * dm).sum(1), atol=1.0e-6, rtol=0)
            estimates.extend((qs * dm).sum(1))
    np.testing.assert_allclose(estimates, profiles.saturated_TCWV_mm, atol=1.0e-6, rtol=0)
    return np.array(estimates)


def run():
    a = prior()
    unaltered = reference_columns()[a.profile.to_numpy()]
    original = a.TCWV_mm.to_numpy()
    W = original * a.alpha.to_numpy()
    x = W / unaltered
    rows = []
    for label, w in zip(["budget", "cold", "warm"], np.load(OUT / "weights-THAR.npy")):
        lo, mid, hi = quant(x, w)
        # Compute differences for each paired state before taking weighted medians.
        gain = quant(W - original, w)[1]
        hours = round(crossing_hours())  # the seven-hour approximation in section 4.2
        rows.append(
            dict(
                stage=label,
                W_median_mm=quant(W, w)[1],
                paired_saturation_median_mm=quant(unaltered, w)[1],
                median_ratio=mid,
                p05_ratio=lo,
                p95_ratio=hi,
                weight_above=w[x > 1].sum(),
                paired_difference_mm=quant(W - unaltered, w)[1],
                saturation_gain_mm=quant(unaltered - original, w)[1],
                fitted_gain_mm=gain,
                crossing_hours=crossing_hours(),
                evap_120_7h_mm=evaporated_mm(120, hours),
                flux_7h_W_m2=required_flux(gain, hours),
                # The text uses 6.7 and 10.6 mm. Keep the full-precision result as well.
                flux_from_rounded_gain_W_m2=required_flux(round(gain, 1), hours),
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(REVIEW / "column_check.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
