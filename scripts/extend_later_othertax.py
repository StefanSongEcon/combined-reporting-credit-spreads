"""Extends PR 2's control table with the two pieces that need the firm x state exposure file.

Rows (clean-unit sample, same estimator as control_sets.py: RF nuisances, 5 firm-grouped folds, 10 repetitions)
  current               PR 2's current controls (reproduction check: pooled 0.309)
  later_none            PR 2's rule: drop treated units with observed later footprint (A - share_Se > 0)
  later_full            drop treated units with any frozen pre-period footprint in states adopting in (c, c+4],
                        measured from the exposure file whether or not the unit is observed in those years
  plus_other_tax        current controls + footprint-weighted change in the top corporate tax rate of the firm's
                        states outside its cohort's adopting states (frozen pre-period shares)
  later_full_other_tax  both

other_tax for target k: sum_s Ebar_fs (rate_s,c+k - rate_s,c-1); for avg: post-window mean minus pre-window mean.
Ebar_fs is the frozen pre-period share exactly as in dml_cr.build_stack_frozen.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import control_sets as cs
import control_report as cr
import dml_analysis as da
import dml_cr as dc
from build_dml_dataset import XC, unit_table

REPO = cs.REPO
CACHE = REPO / "data" / "derived" / "extend"
OUT = REPO / "results" / "extend_later_othertax"
ROWS = ["current", "later_none", "later_full", "plus_other_tax", "later_full_other_tax"]


def frozen_shares() -> pd.DataFrame:
    expo = pd.read_csv(REPO / "exposure_10k.csv", dtype={"firm": str})[["firm", "year", "state", "share"]]
    ev = dc.load_events(REPO / "cr_events.csv", timing="enacted", drop_states=["NM"])
    coh = dict(zip(ev.state, ev.cohort))
    out = []
    for e, ev_e in ev.groupby("cohort"):
        ex = expo[expo.year.between(e - 5, e - 1)]
        ny = ex.groupby("firm").year.nunique()
        eb = ex.groupby(["firm", "state"]).share.sum().div(ny, level="firm").rename("ebar").reset_index()
        eb["cohort"], eb["cohort_s"] = e, eb.state.map(coh)
        eb["own"] = eb.state.isin(set(ev_e.state))
        out.append(eb)
    return pd.concat(out, ignore_index=True)


def later_full(eb: pd.DataFrame) -> pd.Series:
    m = (eb.cohort_s > eb.cohort) & (eb.cohort_s <= eb.cohort + 4)
    s = eb[m].groupby(["firm", "cohort"]).ebar.sum()
    s.index = [f"{f}_{c}" for f, c in s.index]
    return s


def other_tax(eb: pd.DataFrame) -> pd.DataFrame:
    rate = pd.read_csv(REPO / "state_panel.csv").set_index(["state", "year"]).tax_rate
    o = eb[~eb.own].copy()
    cols = {}
    for k in (2, 3, 4):
        d = [rate.get((s, c + k), np.nan) - rate.get((s, c - 1), np.nan) for s, c in zip(o.state, o.cohort)]
        cols[f"k{k}"] = np.nan_to_num(np.array(d, float))
    post = [np.nanmean([rate.get((s, c + j), np.nan) for j in range(0, 5)])
            - np.nanmean([rate.get((s, c + j), np.nan) for j in range(-5, 0)]) for s, c in zip(o.state, o.cohort)]
    cols["avg"] = np.nan_to_num(np.array(post, float))
    for t, v in cols.items():
        o[t] = o.ebar * v
    g = o.groupby(["firm", "cohort"])[list(cols)].sum()
    g.index = [f"{f}_{c}" for f, c in g.index]
    return g


def table(panel, row, target, lat, otx):
    st = da.sample(panel, "headline")
    if row == "later_none":
        f = cs.later_footprint(st)
        st = st[~st.unit.isin(f.index[f > 1e-9])]
    elif row.startswith("later_full"):
        treated = st.drop_duplicates("unit").set_index("unit").D == 1
        bad = [u for u in treated.index[treated] if lat.get(u, 0.0) > 1e-9]
        st = st[~st.unit.isin(bad)]
    ld = unit_table(st, k=cs.TARGETS[target])
    x = list(XC)
    if row.endswith("other_tax"):
        ld["other_tax"] = ld.unit.map(otx[target]).fillna(0.0).to_numpy()
        x.append("other_tax")
    return ld, x


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    panel = da.load_panel()
    eb = frozen_shares()
    lat, otx = later_full(eb), other_tax(eb)

    # descriptives
    u = unit_table(da.sample(panel, "headline"))
    u["later"] = u.unit.map(lat).fillna(0.0)
    for t in ("k2", "k3", "k4", "avg"):
        u[f"otx_{t}"] = u.unit.map(otx[t]).fillna(0.0)
    desc = [f"clean sample: {len(u)} units, {int(u.D.sum())} treated",
            f"treated with full later footprint > 0: {int(((u.D == 1) & (u.later > 0)).sum())}; "
            f"controls: {int(((u.D == 0) & (u.later > 0)).sum())}",
            f"PR 2 observed rule drops: {int((cs.later_footprint(da.sample(panel, 'headline')) > 1e-9).sum())}"]
    for t in ("k2", "avg"):
        v = u[f"otx_{t}"]
        desc.append(f"other_tax {t}: nonzero {(v.abs() > 1e-9).mean():.0%}; mean {v.mean():+.3f} pp; sd {v.std():.3f}; "
                    f"treated mean {v[u.D == 1].mean():+.3f}, control mean {v[u.D == 0].mean():+.3f}")
    print("\n".join(desc), flush=True)
    (OUT / "descriptives.txt").write_text("\n".join(desc) + "\n")

    for row in ROWS:
        for target in ("k2", "k3", "k4", "avg"):
            f = CACHE / f"{row}__{target}.npz"
            if f.exists():
                continue
            t0 = time.time()
            ld, x = table(panel, row, target, lat, otx)
            r = cs.fit(ld, x)
            np.savez(f, **r)
            print(f"{row}__{target}: theta {r['theta']:.4f} se {r['se']:.4f} n {len(ld)} "
                  f"(treated {int(ld.D.sum())}) in {time.time() - t0:.0f}s", flush=True)

    def load(row, targets):
        out = []
        for t in targets:
            with np.load(CACHE / f"{row}__{t}.npz") as z:
                out.append({k: (z[k] if z[k].ndim else z[k].item()) for k in z.files})
        return out

    base_p, base_a = load("current", cr.POOLED), load("current", ["avg"])
    rows = []
    for row in ROWS:
        p, a = load(row, cr.POOLED), load(row, ["avg"])
        rec = {"row": row, "n_units_avg": len(a[0]["unit"]),
               "pooled": cr.point(p), "pooled_se": cr.level_se(p),
               "avg": cr.point(a), "avg_se": cr.level_se(a)}
        if row != "current":
            dp, da_ = cr.paired(p, base_p), cr.paired(a, base_a)
            rec |= {"pooled_diff": dp["diff"], "pooled_diff_se": dp["se"], "avg_diff": da_["diff"], "avg_diff_se": da_["se"]}
        rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "estimates.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
