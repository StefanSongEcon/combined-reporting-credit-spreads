"""Tests of the control-set comparison, on synthetic data and on the column lists (no estimate is read).

Question  Do control_sets.py and control_report.py compare control sets correctly?
Reads     column names and unit tables from data/derived/dml_panel.parquet
Writes    nothing
Run       python scripts/test_controls.py   (about 2 minutes)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import control_report as cr
import control_sets as cs
from control_sets import dc

warnings.filterwarnings("ignore")


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    assert ok, name


def test_columns() -> None:
    cols = [c for g in cs.GROUPS.values() for c in g]
    check("groups split the 21 controls without overlap", sorted(cols) == sorted(cs.X_RAW) and len(set(cols)) == 21)
    check("eleven control sets and four sample rules", len(cs.ROWS) == 15 and len(cs.SAMPLE_ROWS) == 4)
    panel = cs.da.load_panel()
    ld = cs.tables(panel, "current", "avg")
    n_coh = ld.cohort.nunique() - 1
    full = dc.design_matrix(*cs.spec(ld, "current")).shape[1]
    for g, members in cs.GROUPS.items():
        _, x = cs.spec(ld, f"drop_{g}")
        check(f"drop_{g} removes exactly its columns", set(cs.XC) - set(x) == {f"pre_{c}" for c in members})
    check("drop_industry removes exactly the industry dummies",
          full - dc.design_matrix(*cs.spec(ld, "drop_industry")).shape[1] == ld.industry.nunique() - 1)
    check("none leaves only the cohort dummies", dc.design_matrix(*cs.spec(ld, "none")).shape[1] == n_coh)
    check("plus_pre_spread adds one column", dc.design_matrix(*cs.spec(ld, "plus_pre_spread")).shape[1] == full + 1)
    for target in cs.TARGETS:
        a = cs.tables(panel, "current", target)
        b = cs.tables(panel, "none", target)
        check(f"same units, order, outcome and treatment across control sets: {target}",
              a[["unit", "dY", "D"]].equals(b[["unit", "dY", "D"]]))
        p = cs.tables(panel, "placebo_accounting_03", target).set_index("unit")
        q = cs.tables(panel, "placebo_accounting_03", "avg").set_index("unit").loc[p.index]
        c = [c for c in p if c.startswith("plc_")]
        check(f"placebo columns use one permutation for every year: {target}", len(c) == 11 and p[c].equals(q[c]))


def test_later() -> None:
    panel = cs.da.load_panel()
    st = cs.da.sample(panel, "headline")
    tr, co = st[st.D == 1], st[st.D == 0]
    check("dose A is zero before enactment and for control units",
          (tr.A[tr.post == 0] == 0).all() and (co.A == 0).all() and (co.share_Se == 0).all())
    y0 = tr[tr.rel_time == 0]
    check("dose A equals the own-cohort footprint in the enactment year", np.allclose(y0.A, y0.share_Se, rtol=0, atol=1e-12))
    f, D = cs.later_footprint(st), st.groupby("unit").D.first()
    check("later footprint: every unit has one, never negative, zero for control units",
          set(f.index) == set(D.index) and f.min() > -1e-12 and (f[D[D == 0].index] == 0).all())
    base = cs.tables(panel, "current", "avg")
    for row, cut in (("later_none", 0.0), ("later_5pct", 0.05)):
        ld = cs.tables(panel, row, "avg")
        check(f"{row} keeps every control unit and exactly the treated units within the limit",
              set(ld.unit) == set(base.unit[base.unit.map(f) <= cut + 1e-9]) and (ld.D == 0).sum() == (base.D == 0).sum())
    for k in (2, 3, 4):
        cur, by = cs.tables(panel, "current", f"k{k}"), cs.tables(panel, "later_by_year", f"k{k}")
        now = st[st.rel_time == k].set_index("unit")
        check(f"later_by_year, year {k}: keeps every unit of the current sample with no later adoption by that year",
              set(by.unit) == {u for u in cur.unit if now.A[u] - now.share_Se[u] <= 1e-9} and (by.D == 0).sum() == (cur.D == 0).sum())
        ld = cs.tables(panel, "later_none", f"k{k}")
        check(f"later_none, year {k}: part of later_by_year, and equal to it in year 4",
              set(ld.unit) < set(by.unit) if k < 4 else set(ld.unit) == set(by.unit))
        yr = tr[(tr.rel_time == k) & tr.unit.isin(ld.unit[ld.D == 1])]
        check(f"later_none, year {k}: no treated unit has footprint in a state that adopted later, by that year",
              len(yr) == (ld.D == 1).sum() and np.allclose(yr.A, yr.share_Se, rtol=0, atol=1e-9))


def synthetic(rng: np.random.Generator, n_firms: int = 200) -> pd.DataFrame:
    """Firms with two units; controls and shocks are correlated within firm; x1 confounds, x2 does not."""
    firm = np.repeat(np.arange(n_firms), 2)
    f = rng.normal(size=(n_firms, 3))[firm]
    x1, x2, u = (np.sqrt(.8) * f + np.sqrt(.2) * rng.normal(size=(2 * n_firms, 3))).T
    D = (rng.random(2 * n_firms) < 1 / (1 + np.exp(-.8 * x1))).astype(int)
    return pd.DataFrame({"unit": np.arange(2 * n_firms), "firm": firm, "industry": "a", "cohort": 1, "D": D,
                         "x1": x1, "x2": x2, "dY": .3 * D + .5 * x1 + u})


def test_paired(n_sim: int = 200) -> None:
    rng = np.random.default_rng(7)
    big = synthetic(rng, 200_000)
    bias = .5 * (big.x1[big.D == 1].mean() - big.x1[big.D == 0].mean())
    d, se = [], []
    for _ in range(n_sim):
        ld = synthetic(rng)
        a = [cs.fit(ld, ["x1", "x2"], learner="ols", n_rep=2)]
        b = [cs.fit(ld, ["x2"], learner="ols", n_rep=2)]
        r = cr.paired(b, a)
        d.append(r["diff"])
        se.append(r["se"])
    d, ratio = np.array(d), np.mean(se) / np.std(d, ddof=1)
    z = (d.mean() - bias) / (d.std(ddof=1) / np.sqrt(n_sim))
    check("dropping the confounder moves the estimate by the omitted bias", abs(z) < 3.5,
          f"mean {d.mean():.4f}, bias {bias:.4f}, z {z:.2f}")
    check("paired SE matches the simulated SD", .8 < ratio < 1.25, f"ratio {ratio:.2f}")
    a1, b1 = [cs.fit(ld, ["x1", "x2"], learner="ols", n_rep=1)], [cs.fit(ld, ["x2"], learner="ols", n_rep=1)]
    gap = (b1[0]["phi"] - a1[0]["phi"])[:, 0]
    check("with one repetition the paired SE is the firm-clustered SE of the difference",
          np.isclose(cr.paired(b1, a1)["se"], dc.cluster_se(gap, ld.firm.to_numpy()), rtol=1e-12)
          and not np.isclose(cr.paired(b1, a1)["se"], dc.cluster_se(gap, ld.unit.to_numpy()), rtol=1e-3))
    same = cr.paired(a, a)
    check("a set minus itself is zero with zero SE", same["diff"] == 0 and same["se"] == 0)
    o = rng.permutation(len(ld))
    shuffled = [{**b[0], "unit": b[0]["unit"][o], "firm": b[0]["firm"][o], "phi": b[0]["phi"][o]}]
    check("row order does not matter", np.isclose(cr.paired(shuffled, a)["se"], r["se"], rtol=1e-12))


def test_reading() -> None:
    check("reading: differs", cr.reading(.10, .02) == "differs")
    check("reading: detectable but small", cr.reading(.03, .01) == "detectable but small")
    check("reading: no detectable difference", cr.reading(.10, .08) == "no detectable difference")
    check("published columns hold no arm, firm or year counts",
          not [c for c in cr.COLUMNS if c.startswith("n_") and c != "n_units"])


if __name__ == "__main__":
    test_columns()
    test_later()
    test_reading()
    test_paired()
