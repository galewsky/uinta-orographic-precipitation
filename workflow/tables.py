"""Reconstruct the numerical cells in Tables S1–S11. Compare at the printed precision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from paths import BUILD, FIG, OUT, REVIEW, ROOT, B
from refit import quant
from states import reference


def compute(fits=OUT, review=REVIEW):
    def sheet(n):
        return pd.read_csv(review / f"{n}.csv")

    result = {i: [] for i in range(1, 12)}
    sites = pd.read_csv(fits / "sites.csv")
    for r in sites.itertuples():
        result[1].append(
            [r.target_id, r.name, r.ELA_m, r.sensitivity_m if r.target_id < 20 else "--"]
        )
    for row, (_, s) in zip(result[1], sites.iterrows()):
        row.extend(
            s[f"{method}_{c}_mid"] for c in ("9.3", "5") for method in ("uniform", "orographic")
        )
    for st in pd.read_csv(FIG / "stations-plotted.csv").itertuples():
        result[2].append([st.map_label, st.name, st.id, st.lat, -st.lon, st.elevation_m])
    screening = pd.read_csv(REVIEW / "inflow.csv").set_index(["case", "c"])
    for key in ("base", "RH75", "RH80", "U4", "sector"):
        v = screening.loc[key]
        result[3].append(
            [
                v.profiles.iloc[0],
                v.days.iloc[0],
                *v.loc[[9.3, 5.0], ["rise", "ratio", "W"]].values.ravel(),
            ]
        )
    df = pd.read_csv(fits / "fits.csv")
    grad = pd.concat([sheet("gradient"), sheet("reconstruction").query("method=='SB'")])
    grad = grad.set_index(["source", "method", "sample", "c"]).sort_index()
    main = {}
    s4 = []
    for c in (9.3, 5.0):
        for label in ("THAR", "weighted"):
            z = df[(df.cooling_K == c) & (df.targets == label)].iloc[0]
            if label == "THAR":
                main[c] = z
            s4.append(
                [
                    z.observed_rise_m,
                    z.uniform_rise_m,
                    z.orographic_rise_m,
                    z.uniform_rmse_m,
                    z.orographic_rmse_m,
                    z.west_mm_median,
                    z.north_mm_median,
                    z.ratio_median,
                    (z.ratio_p05, z.ratio_p95),
                    z.TCWV_mid,
                    z.relative_mid,
                ]
            )
        alt = sheet("aarfits").set_index("case").loc[f"AAR{c}"]
        un = grad.loc["AAR", "one", "all", c]
        s4.append(
            [
                alt.observed,
                un.delta,
                alt.rise,
                un.rmse,
                alt.rmse,
                alt.Pw,
                alt.Pn,
                alt.ratio,
                (alt.ratio_lo, alt.ratio_hi),
                alt.W,
                alt.matched,
            ]
        )
    result[4] = list(zip(*s4))
    geom = sheet("geometry").set_index("target_id")
    for s in (
        pd.read_csv(B / "glaciers.csv").set_index("target_id").loc[sites.target_id].itertuples()
    ):
        g = geom.loc[s.Index]
        result[5].append(
            [
                s.Index,
                g.area,
                g.toe,
                g["head"],
                g.relief,
                g.upper_aspect_deg,
                s.reference,
                s.AAR,
                s.Laabs2011,
                str(s.source_FIDs).replace(",", ", "),
            ]
        )
    for source in ["THAR", "AAR"]:
        for method in ["one", "two", "linear", "Wgradient", "SB"]:
            row = []
            for c in (9.3, 5.0):
                inside = grad.loc[source, method, "all", c]
                omitted = grad.loc[source, method, "block5", c]
                row.extend([inside.rmse, omitted.rmse, omitted.W, omitted.N])
            result[6].append(row)
    uniform = sheet("uniform").query("scenario=='{}'").set_index(["c", "extraW"])
    altered = pd.concat([sheet("sensitivity"), sheet("spatial")]).set_index("case")
    for c in (9.3, 5.0):
        for offset in [0, 1, 2, 3, 3.3]:
            u = uniform.loc[c, offset]
            if offset:
                s = altered.loc[f"{c:g}K_west{offset}"]
                cells = [s.rise, s.rmse, s.Pw, s.Pn, s.ratio]
            else:
                z = main[c]
                cells = [
                    z.orographic_rise_m,
                    z.orographic_rmse_m,
                    z.west_mm_median,
                    z.north_mm_median,
                    z.ratio_median,
                ]
            result[7].append([u.P, u.delta, u.rms, *cells])
    for case in (
        "main",
        "melt3",
        "melt6",
        "JJA-1.5",
        "JJA1.5",
        "lapse4.5",
        "lapse8.5",
        "MaySep15",
        "ela100",
        "ela200",
        "upper",
    ):
        row = []
        for c in (9.3, 5.0):
            if case == "main":
                z = main[c]
                row.extend(
                    [z.west_mm_median, z.north_mm_median, z.ratio_median, z.orographic_rmse_m]
                )
            else:
                s = altered.loc[f"{c:g}K_{case}"]
                row.extend([s.Pw, s.Pn, s.ratio, s.rmse])
        result[8].append(row)
    stages = sheet("stages").set_index("stage")
    raw = reference().query("humid_inflow")
    lo, mid, hi = quant(raw.TCWV_mm.to_numpy(), np.cos(np.deg2rad(raw.lat.to_numpy())))
    result[9].append([mid, (lo, hi), 1.0, "--", "--"])
    for key in ("initial", "H500_6000", "stable", "budget", "positive", "cold", "warm"):
        if key == "positive":
            y = sheet("information").query("run=='free' and stage=='positive'").iloc[0]
            result[9].append([y.W, (y.W_lo, y.W_hi), y.alpha, y.rel, y.above * 100])
        else:
            y = stages.loc[key]
            result[9].append([y.W, (y.W_05, y.W_95), y.alpha, y.rel, y.exceed * 100])
    for k in ("direction_from_deg", "speed", "T_lowest_C", "H", "gam", "N", "alpha", "D", "B"):
        row = []
        for name in ("budget", "cold", "warm"):
            r = stages.loc[name]
            unit = 1000 if k in ["B", "H"] else 1
            row.append(
                tuple(r[k + s] / unit for s in ("", "_05", "_95"))
                if k in ["alpha", "D", "B"]
                else r[k] / unit
            )
        result[10].append(row)
    for case in ("main", "alpha25", "alpha75", "Dhalf", "D150pct", "tau500", "tau2000"):
        row = []
        for c in (9.3, 5.0):
            if case == "main":
                z = main[c]
                row.extend(
                    [
                        z.TCWV_mid,
                        stages.loc["cold" if c == 9.3 else "warm", "alpha"],
                        z.days_median,
                        z.orographic_rise_m,
                    ]
                )
            else:
                y = altered.loc[f"{c:g}K_{case}"]
                row.extend([y.W, y.alpha, y.D, y.rise])
        result[11].append(row)
    return result


def agrees(printed, value):
    if isinstance(value, str):
        return printed == value
    s = (
        printed.replace(",", "")
        .replace("$", "")
        .replace("{", "")
        .replace("}", "")
        .replace(r"\%", "")
    )
    if s.startswith(">"):
        return value > float(s[1:])
    if isinstance(value, tuple):
        tokens = s.replace("(", " ").replace(")", " ").replace("--", " ").split()
        return len(value) == len(tokens) and all(agrees(t, x) for t, x in zip(tokens, value))
    precision = len(s.split(".")[1]) if "." in s else 0
    return np.isfinite(value) and abs(float(s) - value) <= 0.5 * 10**-precision + 1e-9


def check(ref, got):
    rows = []
    for key, obs in got.items():
        expected = ref[str(key)]
        assert len(obs) == len(expected)
        for i, (p, v) in enumerate(zip(expected, obs)):
            if key not in [1, 2, 5]:
                p = p[1:]
            assert len(p) == len(v), (key, i, p, v)
            for j, (s, x) in enumerate(zip(p, v)):
                rows.append(
                    dict(
                        table=key,
                        row=i + 1,
                        cell=j + 1,
                        printed=s,
                        computed=str(x),
                        ok=agrees(s, x),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    from table_snapshot import parse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--supplement", type=Path, help="Optional updated supplement to audit in read-only mode"
    )
    args = parser.parse_args()
    ref = (
        parse(args.supplement)
        if args.supplement
        else json.loads((ROOT / "reference/tables.json").read_text())
    )
    trace = check(ref, compute())
    trace.to_csv(BUILD / "table-checks.csv", index=False)
    print(trace.groupby("table").ok.agg(["sum", "size"]))
    print(trace[~trace.ok].to_string(index=False))
    if not trace.ok.all():
        raise SystemExit("Review differences in table-checks.csv.")
