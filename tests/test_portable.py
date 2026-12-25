"""Small synthetic checks that need no terrain, station data, or saved fits."""

import json

import numpy as np
import pytest

from balance import solve, fractions
from flow import maxbg
from lake import crossing_hours, evaporated_mm, required_flux
from prepare_glaciers import features_digest
from thermo import primary


def test_crossing_units():
    assert crossing_hours() == pytest.approx(190 / 27)
    assert evaporated_mm(120, 7) == pytest.approx(1.2096)
    assert required_flux(1, 1) == pytest.approx(2_500_000 / 3600)
    for gain in (6.7, 10.6):
        assert evaporated_mm(required_flux(gain, 7), 7) == pytest.approx(gain)
    with pytest.raises(ValueError):
        crossing_hours(speed_ms=0)
    with pytest.raises(ValueError):
        required_flux(1, 0)


def test_seasonal_balance_and_lapse_rate():
    t = np.array([-8, -8, -6, -4, 0, 4, 8, 7, 5, -3, -6, -8], dtype=float)
    assert fractions.sum() == pytest.approx(1)
    assert fractions[4:9].sum() == 0
    # All winter precipitation is solid at 3000 m. Only May–September melt.
    p = 5 * (365 / 12) * (1 + 5 + 9 + 8 + 6)
    assert solve(p, t) == pytest.approx(3000, abs=1e-6)
    assert solve(p, t + 0.65) == pytest.approx(3100, abs=1e-6)


def test_signed_terrain_water_budget():
    # With 2 mm/day background the dry cell clips to zero, yielding (8 + 0)/2.
    assert maxbg(np.array([[6.0, -4.0]]), 4.0) == pytest.approx(2)


def test_vapor_and_lapse_rate_change_together():
    state = primary(270.0, np.array([2000.0, 4000.0]))
    assert state["W_inf"][1] == pytest.approx(2 * state["W_inf"][0])
    assert state["gamma"][1] == pytest.approx(state["gamma"][0] / 2)


def test_provider_order_can_change_but_feature_contents_cannot(tmp_path):
    path = tmp_path / "export.geojson"
    rows = [{"id": i, "properties": {"count": i}} for i in range(56)]
    path.write_text(json.dumps({"features": rows}))
    original = features_digest(path)
    rows.reverse()
    path.write_text(json.dumps({"features": rows}))
    assert features_digest(path) == original
    rows[0]["properties"]["count"] = 0
    path.write_text(json.dumps({"features": rows}))
    assert features_digest(path) != original
    path.write_text(json.dumps({"features": rows[:-1]}))
    with pytest.raises(ValueError):
        features_digest(path)
