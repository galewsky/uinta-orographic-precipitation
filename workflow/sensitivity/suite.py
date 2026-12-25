import numpy as np
import pandas as pd
from core import assess, grids, model, obs, posterior, readfields, runloss, thar, weights, west

from paths import OUT
from paths import REVIEW as R

rows = []


def suite(c, mat, L):
    def run(
        case,
        tag=None,
        w=weights,
        y=obs,
        sd=100.0,
        reg=0.0,
        keep=(),
        top=5000,
        full=True,
        extras=False,
        save=False,
        **kw,
    ):
        key = f"{c:g}K_" + case
        D, b = grids(84, 200, top) if full else grids(42, 100, top)
        cv, met = model(c, **kw)
        loss = runloss(mat, L, w, cv, y, D, b, keep, sd, reg)

        def add(tag, **opts):
            row = assess(
                tag,
                loss,
                D,
                b,
                mat,
                w,
                met,
                y,
                check=sd == 100 and reg == 0 and not keep,
                save=save and key == tag,
                **opts,
            )
            row.update(Dcount=len(D), Bcount=len(b))
            rows.append(row)
            pd.DataFrame(rows).to_csv(R / "sensitivity.csv", index=False)

        add(key)
        if extras:
            h = 1 if c == 9.3 else 2
            wt = np.load(OUT / "weights-THAR.npy")[h]
            np.testing.assert_allclose(posterior(loss, D, b).sum(1), wt, atol=1.0e-10)
            for tag, opts in [
                ("alpha25", dict(aw=0.25)),
                ("alpha75", dict(aw=0.75)),
                ("Dhalf", dict(dc=0.5)),
                ("D150pct", dict(dc=1.5)),
                ("Dbroad", dict(width=0.7)),
                ("Dtight", dict(width=0.12)),
                ("D120", dict(dc=1.85, width=0.12)),
                ("Dlong_alpha25", dict(dc=1.5, aw=0.25)),
            ]:
                add(f"{c:g}K_" + tag, **opts)

    return run


mat, L = readfields()
for c in [9.3, 5.0]:
    run = suite(c, mat, L)
    run("base", extras=True, save=True)
    for diff in (1, 2, 3, 3.3):
        run(f"west{diff}", dw=diff)
    for diff in (1, 2, 3, 3.3):
        run(f"northWarm{diff}", dn=-diff, full=False)
    for n, w in [
        (0.35, 0.35),
        (0.4, 0.4),
        (0.45, 0.45),
        (0.50, 0.50),
        (0.35, 0.50),
        (0.50, 0.35),
        (0.4, 0.5),
        (0.4, 0.35),
    ]:
        run("TH%d_%d" % (round(100 * n), round(100 * w)), y=thar(n, w), full=False)
    run("selection373", y=obs + np.where(west, 24.4285714, -38.1052632), full=False)
    for x in (3, 4, 6):
        run(f"melt{x}", melt=x)
    for x in (-1.5, 1.5):
        run(f"JJA{x}", jja=x)
    for x in (4.5, 8.5):
        run(f"lapse{x}", gamma=x)
    run("MaySep15", summer=0.15)
    run("westMelt3", wm=0.6, full=False)
    for x in (50, 150, 200):
        run(f"sd{x}", sd=x)
    run("shared100", reg=100.0)
    run("shared150", reg=150.0, full=False)
    if c == 5.0:
        run("B8k", top=8000)
        run("melt6B8k", melt=6, top=8000, full=False)
        run("JJA1.5B8k", jja=1.5, top=8000, full=False)
for tau in [500, 2000]:
    mat, L = readfields(tau)
    for c in [9.3, 5.0]:
        run = suite(c, mat, L)
        run(f"tau{tau}", save=True)
