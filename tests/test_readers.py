"""Cross-read the two files used by OGGM and the seasonal check with independent Python readers."""

import h5py
import numpy as np

from paths import B


def test_both_netcdf_files():
    import netCDF4

    inputs = [
        next((B / "gcm-precipitation-v1").glob("*.nc")),
        B / "full-glacier-inverse-v1/inputs/climate-central-1.nc",
    ]
    for p in inputs:
        with h5py.File(p, "r") as h, netCDF4.Dataset(p) as z:
            z.set_auto_maskandscale(False)
            for key, var in z.variables.items():
                np.testing.assert_array_equal(h[key][...], var[...], err_msg=key)
