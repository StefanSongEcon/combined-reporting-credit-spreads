"""Mechanism DiDs from the identification memo's channel panel, on the later-adoption sample and the clean sample.

Channels (memo, Figure 1c)       Outcomes
  A  state tax                   state_etr = txs / (pi - pifo), clipped to [0, 1]; state_tax_l = txs / lagged assets
  C1 leverage                    book_lev, mkt_lev
  C2 cash                        cash_at, ocf_l = oancf / lagged assets
  B1 risk                        log_roa_vol (Welsch's forward ROA volatility, quarterly, t..t+2)
  real activity                  capx_l, rd_l (capex and R&D / lagged assets)
  negative control               pifo_l = foreign pretax income / lagged assets (foreign taxes, txfo, not in hand)

Samples   clean: PR 1's clean-unit sample (526 units). later: clean minus treated units with any frozen pre-period
          footprint in states adopting in (c, c+4], from the exposure file (extend_later_othertax.later_full).
Targets   avg (post mean - pre mean) and years 2-4 pooled (equal-weight mean of k = 2, 3, 4 vs k = -1), as in PR 2.
Estimator control_sets.fit unchanged: RF nuisances, 5 firm-grouped folds, 10 repetitions, seed 0; same 21 pre-period
          covariates plus industry and cohort dummies. Outcomes are measured on the spread firm-years of the stack.
Run       OMP_NUM_THREADS=4 python3 -u scripts/mechanism_dids.py   (about 28 minutes; CR_ROOT and CR_ANNUAL locate the
          Compustat files)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import control_sets as cs
import control_report as cr
import dml_analysis as da
import extend_later_othertax as ex
from build_dml_dataset import XC, unit_table

REPO = cs.REPO
ROOT = Path(os.environ.get("CR_ROOT", REPO.parent))   # holds cash_holdings/raw/CompuStat.csv
CRD = REPO                                            # roa_vol.csv (build_roa_vol.py)
ANNUAL = Path(os.environ.get("CR_ANNUAL", Path.home() / "Downloads/szhqqjdds6akxsaf.csv"))  # comp.funda txs, pi, pifo, oancf
CACHE = REPO / "data" / "derived" / "mechanism"
OUT = REPO / "results" / "mechanism_later_sample"
OUTCOMES = {"state_etr": ("A: state tax", "State ETR"), "state_tax_l": ("A: state tax", "State tax / lagged assets"),
            "book_lev": ("C1: leverage", "Book leverage"), "mkt_lev": ("C1: leverage", "Market leverage"),
            "cash_at": ("C2: cash", "Cash / assets"), "ocf_l": ("C2: cash", "Operating cash flow / lagged assets"),
            "log_roa_vol": ("B1: risk", "Log forward ROA volatility"),
            "capx_l": ("Real activity", "Capex / lagged assets"), "rd_l": ("Real activity", "R&D / lagged assets"),
            "pifo_l": ("Negative control", "Foreign pretax income / lagged assets")}
TARGETS = ["avg", "k2", "k3", "k4"]


def winsor(s, p=0.01):
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def outcomes() -> pd.DataFrame:
    c = pd.read_csv(ROOT / "cash_holdings/raw/CompuStat.csv", dtype={"gvkey": str}, low_memory=False)
    c = c[(c.datafmt == "STD") & (c.indfmt == "INDL") & (c.consol == "C")]
    c["gvkey"] = c.gvkey.str.zfill(6)
    c = c.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")
    a = pd.read_csv(ANNUAL, dtype={"gvkey": str}, low_memory=False)
    a = a[a.indfmt == "INDL"]
    a["gvkey"] = a.gvkey.str.zfill(6)
    a = a.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")
    c = c.merge(a[["gvkey", "fyear", "txs", "pi", "pifo", "oancf"]], on=["gvkey", "fyear"], how="left")
    c = c.sort_values(["gvkey", "fyear"])
    g = c.groupby("gvkey")
    lag = g["at"].shift(1).where(g.fyear.shift(1) == c.fyear - 1)
    lag = lag.where(lag > 0)
    dom = c.pi - c.pifo.fillna(0)
    c["state_etr"] = (c.txs / dom.where(dom > 0)).clip(0, 1)
    c["state_tax_l"] = c.txs / lag
    c["ocf_l"] = c.oancf / lag
    c["capx_l"] = c.capx / lag
    c["rd_l"] = c.xrd.fillna(0) / lag
    c["pifo_l"] = c.pifo / lag
    v = pd.read_csv(CRD / "roa_vol.csv", dtype={"gvkey": str})
    v["gvkey"] = v.gvkey.str.zfill(6)
    c = c.merge(v[["gvkey", "fyear", "log_roa_vol"]], on=["gvkey", "fyear"], how="left")
    keep = ["state_etr", "state_tax_l", "ocf_l", "capx_l", "rd_l", "pifo_l", "log_roa_vol"]
    return c[["gvkey", "fyear"] + keep].rename(columns={"gvkey": "firm", "fyear": "year"})


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    panel = da.load_panel()
    st0 = da.sample(panel, "headline")
    st0 = st0.drop(columns=[c for c in ["state_etr", "state_tax_l", "ocf_l", "capx_l", "rd_l", "pifo_l",
                                         "log_roa_vol"] if c in st0])
    st0 = st0.merge(outcomes(), on=["firm", "year"], how="left", validate="many_to_one")
    for v in ["state_tax_l", "ocf_l", "capx_l", "rd_l", "pifo_l", "log_roa_vol"]:
        st0[v] = winsor(st0[v])
    lat = ex.later_full(ex.frozen_shares())
    treated = st0.drop_duplicates("unit").set_index("unit").D == 1
    drop = [u for u in treated.index[treated] if lat.get(u, 0.0) > 1e-9]
    samples = {"later": st0[~st0.unit.isin(drop)], "clean": st0}

    cov = st0.groupby("D")[list(OUTCOMES)].apply(lambda d: d.notna().mean()).T.round(2)
    print("outcome coverage on stack firm-years (share non-missing) by D:\n" + cov.to_string(), flush=True)
    cov.to_csv(OUT / "coverage.csv")

    for sname, st in samples.items():
        for y in OUTCOMES:
            s = st.assign(y=st[y])
            for t in TARGETS:
                f = CACHE / f"{sname}__{y}__{t}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                ld = unit_table(s, k=cs.TARGETS[t])
                r = cs.fit(ld, list(XC))
                np.savez(f, **r)
                print(f"{sname}__{y}__{t}: theta {r['theta']:+.4f} se {r['se']:.4f} n {len(ld)} "
                      f"(treated {int(ld.D.sum())}) in {time.time() - t0:.0f}s", flush=True)

    def load(name, ts):
        out = []
        for t in ts:
            with np.load(CACHE / f"{name}__{t}.npz") as z:
                out.append({k: (z[k] if z[k].ndim else z[k].item()) for k in z.files})
        return out

    rows = []
    for sname in samples:
        for y, (ch, lab) in OUTCOMES.items():
            a, p = load(f"{sname}__{y}", ["avg"]), load(f"{sname}__{y}", cr.POOLED)
            pre_mean = samples[sname].loc[(samples[sname].D == 1) & (samples[sname].post == 0), y].mean()
            rows.append({"sample": sname, "channel": ch, "outcome": y, "label": lab, "treated_pre_mean": pre_mean,
                         "avg": cr.point(a), "avg_se": cr.level_se(a), "n_avg": len(a[0]["unit"]),
                         "n_treated_avg": None,
                         "k2to4": cr.point(p), "k2to4_se": cr.level_se(p)})
    res = pd.DataFrame(rows).drop(columns="n_treated_avg")
    res["avg_t"], res["k2to4_t"] = res.avg / res.avg_se, res.k2to4 / res.k2to4_se
    res.to_csv(OUT / "estimates.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
