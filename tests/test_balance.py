"""Validate both the mass at a specified height and the inferred zero of that function."""

import numpy as np
import pytest
from scipy.optimize import brentq

from balance import fractions, season, solve
from paths import B
from refit import T, common


def test_equal_days_and_mass():
    np.testing.assert_array_equal(season, [31, 28, 31, 30, 0, 0, 0, 0, 0, 31, 30, 31])
    assert season.sum() == 212
    np.testing.assert_allclose(fractions[season > 0] / season[season > 0], 1 / 212)
    assert np.isclose(np.sum(fractions * 3901.2), 3901.2)
    np.testing.assert_allclose(fractions[[11, 0, 1]].sum(), 90 / 212)


@pytest.mark.parametrize("bad", [np.nan, -1, 0, np.inf])
def test_no_ela_for_invalid_precipitation(bad):
    with pytest.raises(ValueError):
        solve(bad, T[0])


def test_lapse_rate_translation():
    # Uniformly changing air temperature translates the entire balance curve.
    p = np.geomspace(20, 20000, 23)
    np.testing.assert_allclose(solve(p, T + 4.3) - solve(p, T), 4.3 / 0.0065, atol=2e-7, rtol=0)
    assert (solve(2 * p, T) < solve(p, T)).all()


@pytest.fixture(scope="module")
def oggm_model(tmp_path_factory):
    # OGGM writes configuration at first import. Use a disposable home for that import.
    from importlib.metadata import version
    from unittest.mock import patch

    assert version("oggm") == "1.6.3"
    with patch.dict("os.environ", HOME=str(tmp_path_factory.mktemp("oggm"))):
        from oggm import cfg
        from oggm.core.massbalance import MonthlyTIModel

        cfg.initialize_minimal(logging_level="WARNING")

        class ClimateFile:
            hemisphere = "nh"

            def get_filepath(self, filename, filesuffix=""):
                return str(B / "full-glacier-inverse-v1/inputs/climate-central-1.nc")

        m = MonthlyTIModel(
            ClimateFile(), melt_f=5, temp_bias=0, prcp_fac=1, bias=0, check_calib_params=False
        )
    m.ref_hgt = 3000.0
    m.grad = np.full(12, -0.0065)
    assert m.t_solid == 0 and m.t_liq == 2 and m.t_melt == -1
    return m, cfg.SEC_IN_YEAR


@pytest.mark.parametrize("cooling", [9.3, 5.0])
def test_against_oggm(cooling, oggm_model):
    m, seconds = oggm_model
    temp = T + (9.3 - cooling)
    total = np.array([700.0, 1800.0, 3500.0, 6000.0, 10000.0])
    ours = solve(total[:, None] * np.ones((1, 23)), temp)
    errors = []
    residuals = []
    for j in range(23):
        m.temp = temp[j].copy()

        def annual(z):
            return float(m.get_annual_mb(np.array([z]), year=2001)[0]) * seconds * m.rho

        for k, p in enumerate(total):
            m.prcp = p * fractions
            direct = brentq(annual, -10000, 12000, xtol=1.0e-8)
            errors.append(abs(ours[k, j] - direct))
            residuals.append(abs(annual(ours[k, j])))
            # Off-root test prevents a sign or scale error from cancelling.
            z = common[j]
            t = temp[j] - 0.0065 * (z - 3000)
            independent = (
                m.prcp * np.where(t <= 0, 1.0, np.where(t >= 2, 0.0, 1 - t / 2))
            ).sum() - 5 * 365 / 12 * np.maximum(t + 1, 0).sum()
            assert abs(annual(z) - independent) < 1.0e-6
    print(cooling, "K, OGGM maximum differences in m and mm:", max(errors), max(residuals))
    assert max(errors) < 1e-6 and max(residuals) < 1e-6
