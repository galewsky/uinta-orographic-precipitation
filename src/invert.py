"""Two shared cooling levels. Refit the water-constrained terrain model from prepared inputs."""

import numpy as np
import pandas as pd

from flow import limit
from paths import S
from states import profiles, read_profiles

bg = (np.arange(200) + 0.5) * 25
cases = [9.3, 5.0]


def prior():
    g = read_profiles(S / "profiles.csv")
    check = profiles()
    for k in [
        "speed",
        "T_lowest_C",
        "direction_from_deg",
        "days",
        "weight",
        "hmin",
        "TCWV_mm",
        "h0",
    ]:
        np.testing.assert_allclose(g[k], check[k], rtol=1e-8)
    u = np.random.default_rng(261216).random(len(g))
    width = np.log(6000 / g.hmin)
    chunks = []
    for j in (0, 1):
        h = np.exp(np.log(g.hmin) + (u + 0.5 * j) % 1 * width)
        p = g.copy()
        p["alpha"] = h / g.h0
        p["prior"] = g.weight * width * np.exp(-0.5 * (np.log(p.alpha) / 0.5) ** 2)
        p["H"] = h
        p["profile"] = g.index
        for worker in range(5):
            a = p.iloc[worker::5]
            for i in range(0, len(a), 128):
                block = a.iloc[i : i + 128].copy()
                block["file"] = f"r{j}-w{worker}-{i:05d}.npz"
                block["position"] = np.arange(len(block))
                chunks.append(block)
    return pd.concat(chunks, ignore_index=True)


def charges(m, part):
    y = np.column_stack(
        [
            part.direction_from_deg,
            np.log(part.speed),
            np.log(part.H),
            part.T_lowest_C,
            part.days / 212,
            np.zeros(len(part)),
        ]
    )
    x, ok, z = m.transform(y)
    assert ok.all()
    fields = []
    lim = []
    for v, s, d, w in zip(x, part.speed, part.days, z["TCWV_mm"]):
        raw = m.f.signed_orographic_field(v)
        fields.append(raw.ravel()[m.f.indices])
        lim.append(limit(raw / d, v[0], s, w))
    return np.array(fields), np.array(lim)
