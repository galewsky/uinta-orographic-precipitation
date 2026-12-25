"""Join by published IDs, compare inventory boundaries, and verify forcing physics."""

import numpy as np
import pandas as pd
import pytest

from paths import B, S
from prepare_glaciers import OUTLINES, ROOT, SOURCE, matches_inventory
from refit import common, original, thar, weber
from states import reference
from thermo import primary, rho_s


def test_spatial_checksums():
    for key in (SOURCE, OUTLINES):
        assert matches_inventory(key, ROOT / key)


def test_glacier_identities_and_maps(sb):
    import geopandas as gp
    from shapely import union_all

    sites = pd.read_csv(B / "glaciers.csv")
    targets = pd.read_csv(B / "bayesian-sb-western-v1/inputs/targets.csv")
    outlines = (
        gp.read_file(B / "uniform-precipitation-western-v1/inputs/targets.gpkg", layer="outlines")
        .set_index("target_id")
        .loc[sites.target_id]
    )
    original_geo = (
        gp.read_file(B / "mountain-constraints-v1/sources/paleoglacier-uinta.geojson")
        .to_crs(32612)
        .set_index("FID")
    )
    np.testing.assert_array_equal(sites.target_id, targets.target_id)
    assert sites.target_id.is_unique and sites.Laabs2011.is_unique and len(outlines) == 23
    np.testing.assert_array_equal(sites.reference, common)
    np.testing.assert_array_equal(sites.source_FIDs.astype(str), targets.source_FIDs.astype(str))
    assert sites.loc[sites.target_id == 22, "source_FIDs"].item() == "322,323"
    np.testing.assert_allclose(outlines.geometry.centroid.x, sites.x, atol=0.05, rtol=0)
    np.testing.assert_allclose(outlines.geometry.centroid.y, sites.y, atol=0.05, rtol=0)
    assigned = []
    for site in sites.itertuples():
        ids = list(map(int, site.source_FIDs.split(",")))
        assigned.extend(ids)
        shape = union_all(original_geo.loc[ids].geometry)
        polygon = outlines.loc[site.target_id].geometry
        assert shape.symmetric_difference(polygon).area / polygon.area < 1.0e-4
    assert len(set(assigned)) == len(assigned) == 24
    assert abs(union_all(outlines.geometry).area - outlines.geometry.area.sum()) < 1.0
    np.testing.assert_allclose(sb.f.W.sum(1), 1.0, atol=1e-10, rtol=0)
    assert np.min(sb.f.W) >= 0


def test_selection_and_printed_values():
    d = pd.read_csv(B / "glaciers.csv")
    assert np.mean(thar) - np.mean(weber) == pytest.approx(373.466, abs=0.01)
    assert common[:15].mean() - common[15:].mean() == 436
    assert d.AAR.iloc[:15].mean() - d.AAR.iloc[15:].mean() == 441.625
    np.testing.assert_allclose(original[:15].mean() - original[15:].mean(), 486.2)
    e = d.toe + 0.4 * (d["head"] - d.toe)
    assert e[d.target_id == 22].item() == 2540
    assert common[17] == 2524
    assert np.max(np.abs((d.reference - e)[d.target_id != 22])) <= 5


def test_gcm_screen():
    raw = reference()
    # Confirm the temperature bins use the same decimal values on each platform.
    archived = pd.read_csv(
        B / "thermodynamic-inversion-v1/gcm-profiles.csv.gz",
        usecols=["T_lowest_C"],
        float_precision="round_trip",
    )
    np.testing.assert_array_equal(raw.T_lowest_C, archived.loc[raw.index, "T_lowest_C"])
    assert len(raw) == 2123 * 12
    flowing = raw.direction_from_deg.between(225, 315)
    ok = flowing & (raw.u >= 2) & (raw.RH_water >= 0.65)
    assert (flowing.sum(), ok.sum()) == (10274, 7773)
    np.testing.assert_array_equal(ok, raw.humid_inflow)
    s = raw.loc[ok].sort_values("TCWV_mm")
    w = np.cos(np.radians(s.lat))
    quant = np.interp([0.05, 0.5, 0.95], (w.cumsum() - 0.5 * w) / w.sum(), s.TCWV_mm)
    np.testing.assert_allclose(quant, [3.06, 6.05, 10.72], atol=0.005)


def test_alpha_and_stability(atmosphere, sb):
    a = atmosphere
    assert len(a) == 15536 and a.groupby("profile").size().eq(2).all()
    temp = a.T_lowest_C.to_numpy() + 273.15
    h = a.H.to_numpy()
    par = np.column_stack(
        (
            a.direction_from_deg,
            np.log(a.speed),
            np.log(h),
            a.T_lowest_C,
            a.days / 212,
            np.zeros(len(a)),
        )
    )
    _, valid, diag = sb.transform(par)
    assert valid.all()
    np.testing.assert_allclose(diag["TCWV_mm"], a.alpha * a.TCWV_mm, atol=1e-9)
    np.testing.assert_allclose(diag["active_days"], a.days)
    np.testing.assert_allclose(h * rho_s(temp), diag["TCWV_mm"])
    assert np.all((h >= 500) & (h <= 6000))
    assert np.all((diag["N_s"] >= 0.0002) & (diag["N_s"] <= 0.02))
    assert (primary(temp, a.hmin.to_numpy())["N2"] >= 0.0002**2 - 1.0e-15).all()
    assert (primary(temp, a.hmin.to_numpy() - 0.002)["N2"] < 0.0002**2).all()
    g = pd.read_csv(S / "profiles.csv")
    N2 = primary(g.T_lowest_C + 273.15, g.h0)["N2"]
    assert ((N2 >= 0.0002**2) & (N2 <= 0.02**2) & g.h0.between(500, 6000)).sum() == 1047


def test_stability_rejects_impossible_cooling(sb):
    _, valid, _ = sb.transform(np.array([270, np.log(10), np.log(500), 0, 0.3, 1000]))
    assert not valid
