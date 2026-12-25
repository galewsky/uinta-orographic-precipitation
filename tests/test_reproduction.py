"""Regression comparisons use regenerated results only. The original arrays are read-only."""

import json

import numpy as np
import pandas as pd
import pytest

from paths import BUILD, FIG, OUT, REVIEW, ROOT


@pytest.mark.fit
@pytest.mark.parametrize("name", ["fits", "prior", "water", "sites", "primary", "uinta_monthly"])
def test_main_tables(name):
    generated = pd.read_csv(OUT / f"{name}.csv")
    stored = pd.read_csv(ROOT / f"reference/main/{name}.csv")
    pd.testing.assert_frame_equal(generated, stored, atol=1e-6, rtol=1e-9)


@pytest.mark.fit
@pytest.mark.parametrize("c", ["9.3", "5"])
def test_every_draw(c):
    for stem in ("posterior", "fields"):
        name = f"{stem}-{c}.npz"
        with np.load(OUT / name) as got, np.load(ROOT / "reference/main" / name) as ref:
            assert set(got.files) == set(ref.files)
            for k in got.files:
                if k == "ix":
                    np.testing.assert_array_equal(got[k], ref[k])
                else:
                    np.testing.assert_allclose(got[k], ref[k], atol=1e-6, rtol=1.0e-8, err_msg=k)
    meta = json.loads((OUT / f"fields-{c}.json").read_text())
    assert meta["max_glacier_precip_replay_error_mm"] < 1.0e-6
    assert meta["resampled_draws"] == 8192


@pytest.mark.fit
@pytest.mark.parametrize("targets", ["THAR", "weighted"])
def test_weights(targets):
    name = f"weights-{targets}.npy"
    w = np.load(OUT / name)
    assert w.shape == (3, 15536) and np.min(w) >= 0
    np.testing.assert_allclose(w.sum(1), 1, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(
        w, np.load(ROOT / "reference/main" / name), atol=1.0e-10, rtol=1.0e-7
    )


@pytest.mark.replay
def test_all_supplement_entries():
    trace = pd.read_csv(BUILD / "table-checks.csv")
    assert trace.groupby("table").size().tolist() == [184, 60, 40, 66, 230, 80, 80, 88, 40, 27, 56]
    assert trace.ok.all(), trace.loc[~trace.ok]


@pytest.mark.replay
def test_terrain_closure():
    checked = []
    for part in range(3):
        with np.load(REVIEW / f"tau{part}.npz") as z:
            assert np.all(z["peak"] < 1e-6)
            assert z["fields"].shape[:2] == (2, len(z["idx"]))
            checked.extend(z["idx"])
    np.testing.assert_array_equal(sorted(checked), np.arange(15536))


@pytest.mark.replay
def test_no_dry_holdouts_in_manuscript():
    t = pd.read_csv(REVIEW / "holdout_audit.csv")
    published = t[t.targets.isin(["THAR", "AAR"])]
    assert published.n.sum() == 1638400
    assert published.dry.sum() == 0
    for label in ["", "-fine"]:
        for c in ["9.3", "5"]:
            check = pd.read_csv(REVIEW / f"holdouts{label}-{c}.csv")
            assert check.zero_share.eq(0).all()


@pytest.mark.replay
def test_fixed_profile_counts():
    g = pd.read_csv(REVIEW / "grid_check.csv")
    assert (g.n_eligible == 1047).all()
    for c, n, dates in [(9.3, 114, 42), (5.0, 12, 9)]:
        r = g[g.c == c]
        assert len(r) == 3 and r.n100.eq(n).all() and r.dates.eq(dates).all()
        assert r["best"].iloc[1] <= r["best"].iloc[0]
        q = pd.read_csv(REVIEW / f"fixed_{c:g}_k5.csv")
        assert len(q) == n and q.date.nunique() == dates and (q.rmse <= 100).all()


@pytest.mark.replay
def test_independent_randomization():
    # Replicate-level tolerance, not the uncertainty interval on a climate reconstruction.
    alt = pd.read_csv(REVIEW / "independent_states.csv").set_index("c")
    fits = pd.read_csv(OUT / "fits.csv").query("targets=='THAR'").set_index("cooling_K")
    for c in (9.3, 5.0):
        z = alt.loc[c]
        f = fits.loc[c]
        assert abs(z.rise - f.orographic_rise_m) < 5
        assert abs(z.W - f.TCWV_mid) < 1
        assert abs(z.ratio / f.ratio_median - 1) < 0.02


@pytest.mark.replay
def test_resolution():
    v = pd.read_csv(REVIEW / "resolution.csv")
    for c in (9.3, 5.0):
        q = v[v.c == c]
        mid = q[q.dx == 500]
        fine = q[q.dx == 250]
        assert len(mid) == 128 and len(fine) == 64 and set(fine.draw) <= set(mid.draw)
        assert abs(mid.delta_m.median()) < 5 and abs(fine.delta_m.median()) < 5


@pytest.mark.replay
def test_precipitation_decomposition():
    quantities = pd.read_csv(REVIEW / "decompose.csv").set_index(["c", "diagnostic"])
    for c in (9.3, 5.0):
        with np.load(OUT / f"posterior-{c:g}.npz") as a:
            pw = a["precipitation"][:, 15:].mean(1)
            pn = a["precipitation"][:, :15].mean(1)
            west = pw - a["background"]
            north = pn - a["background"]
            np.testing.assert_allclose(west - north, pw - pn)
            assert (west > 0).all() and (north < 0).all()
            for key, x in [
                ("west_net", west),
                ("north_net", north),
                ("W_fraction", west / (pw - pn)),
            ]:
                z = quantities.loc[(c, key)]
                np.testing.assert_allclose(
                    np.quantile(x, [0.05, 0.5, 0.95]), z[["p05", "median", "p95"]]
                )


@pytest.mark.replay
def test_figure_files_and_inputs():
    from pypdf import PdfReader

    for name in [
        "1_location",
        "2_ela",
        "3_precipitation",
        "4_moisture",
        "S1_sampling",
        "S2_reconstruction",
        "S3_duration",
    ]:
        file = FIG / f"figure{name}.pdf"
        pdf = PdfReader(file)
        assert len(pdf.pages) == 1 and len(pdf.pages[0].get_contents().get_data()) > 1000
        assert pdf.pages[0].mediabox.width > 200 and pdf.pages[0].mediabox.height > 100
    plotted = pd.read_csv(FIG / "glaciers-plotted.csv")
    actual = pd.read_csv(ROOT / "inputs/glaciers.csv")
    assert sorted(plotted.target_id) == sorted(actual.target_id)
    assert len(pd.read_csv(FIG / "stations-plotted.csv")) == 10


@pytest.mark.replay
@pytest.mark.parametrize("key", sorted(p.stem for p in (ROOT / "reference/review").glob("*.csv")))
def test_supplement_replay(key):
    baseline = pd.read_csv(ROOT / f"reference/review/{key}.csv")
    if key == "water-stages":
        live = (
            pd.read_csv(REVIEW / "stages.csv")
            .set_index("stage")
            .loc[baseline.stage, ["W_05", "W", "W_95"]]
            .reset_index()
        )
    else:
        live = pd.read_csv(REVIEW / f"{key}.csv")
    if key in {"sites", "reconstruction"}:
        # Earlier exploratory files also contain superseded assignments and hybrid reconstructions.
        baseline = baseline[baseline.source.isin(["THAR", "AAR"])].reset_index(drop=True)
    if key == "aarfits":
        baseline = baseline[
            baseline["case"].isin(["THAR9.3", "THAR5.0", "AAR9.3", "AAR5.0"])
        ].reset_index(drop=True)
    if key == "crosswalk":
        # The current alternative comes from Laabs 2011, Table 3. Compare every retained ELA.
        assert live.Laabs2011.is_unique
        np.testing.assert_array_equal(
            live.Laabs2011, pd.read_csv(ROOT / "inputs/glaciers.csv").Laabs2011
        )
        baseline = baseline.drop(columns=["AAR_alt", "west_table_row_2016"])
        live = live.drop(columns="Laabs2011")
    pd.testing.assert_frame_equal(baseline, live, check_dtype=False, atol=1e-6, rtol=1.0e-7)


@pytest.mark.replay
def test_all_chart_labels_and_numbers():
    import re
    from collections import Counter

    from pypdf import PdfReader

    labels = json.loads((ROOT / "reference/figure-labels.json").read_text())
    originals = json.loads((ROOT / "reference/figure-text.json").read_text())
    assert labels.keys() == originals.keys()
    assert len(labels) == 7
    for name, expected in labels.items():
        content = PdfReader(FIG / name).pages[0].extract_text()
        # PDF readers sometimes join a tick and axis title or split a word
        # at a kerning pair. Keep the order and check numeric tokens separately.
        reference = originals[name]
        numbers = r"[−-]?\d+(?:\.\d+)?"
        assert Counter(re.findall(numbers, content)) == Counter(re.findall(numbers, reference))
        if "".join(content.split()) == "".join(reference.split()):
            continue
        # Two map labels are drawn in a different order in the original Figure 1.
        assert name == "figure1_location.pdf", name
        words = Counter(re.findall(r"[\w.°−-]+", content))
        assert words == Counter(expected), (
            name,
            words - Counter(expected),
            Counter(expected) - words,
        )


@pytest.mark.replay
def test_paired_saturation_diagnostic():
    # Paired, state-weighted comparison. The "saturated" GCM diagnostic
    # preserves the temperature at every level and q above the 100 hPa surface.
    live = pd.read_csv(REVIEW / "column_check.csv").set_index("stage")
    audit = pd.read_csv(REVIEW / "stages.csv").set_index("stage").loc[live.index]
    np.testing.assert_allclose(live.weight_above, audit.saturated_exceeded, atol=1e-10)
    np.testing.assert_allclose(live.median_ratio, audit.satrat, atol=1e-8)
    np.testing.assert_allclose(live.W_median_mm, audit.W, atol=1e-8)
    np.testing.assert_allclose(live.weight_above, [0.850, 0.947, 0.999], rtol=0, atol=0.0005)
    np.testing.assert_allclose(live.fitted_gain_mm, audit.excess, atol=1e-8)


@pytest.mark.fit
def test_discussion_lake_and_vapor(atmosphere):
    from column_check import reference_columns
    from refit import quant

    results = pd.read_csv(REVIEW / "column_check.csv").set_index("stage").loc[["cold", "warm"]]
    np.testing.assert_allclose(results.saturation_gain_mm, [1.56462, 1.55650], rtol=0, atol=1e-5)
    np.testing.assert_allclose(results.fitted_gain_mm, [6.65449, 10.57617], rtol=0, atol=1e-5)
    assert results.saturation_gain_mm.round(1).tolist() == [1.6, 1.6]
    # Saturation at the original temperature is independent of scale height.
    # Combine the two weights per profile to remove the corresponding ties.
    ids = atmosphere.profile.to_numpy()
    np.testing.assert_array_equal(np.bincount(ids), 2)
    gain = reference_columns() - atmosphere.groupby("profile").TCWV_mm.first().to_numpy()
    grouped = [
        quant(gain, np.bincount(ids, weights=w))[1] for w in np.load(OUT / "weights-THAR.npy")[1:]
    ]
    np.testing.assert_allclose(grouped, [1.564624, 1.556499], rtol=0, atol=1e-6)
    np.testing.assert_allclose(grouped, results.saturation_gain_mm, rtol=0, atol=1e-5)
    assert results.fitted_gain_mm.round(1).tolist() == [6.7, 10.6]
    np.testing.assert_allclose(results.flux_7h_W_m2, [660.17, 1049.22], rtol=0, atol=0.01)
    np.testing.assert_allclose(results.flux_from_rounded_gain_W_m2, [665, 1050], rtol=0, atol=2)
    np.testing.assert_allclose(results.evap_120_7h_mm, 1.2096)
    np.testing.assert_allclose(results.crossing_hours, 190 / 27)
