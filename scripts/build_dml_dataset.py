"""Build the single DML dataset: the stacked firm x cohort x year panel with unit-level flags.

Input, in order of preference:
  1. Pulled inputs in the repo root (`firm_panel.csv`, `exposure_10k.csv`, both git-ignored):
     stacks are rebuilt with Stefan's main-spec settings (`run_analysis.load` +
     `dml_cr.build_stack_frozen`, enactment timing, NM dropped, window [-5, +4]) and must
     reproduce the delivered panel row for row (the reproduction gate) before flags are added.
  2. Otherwise the delivered stacked panel `cr_spreads_panel.csv` from CR_DATA_DIR
     (default `../coauthor_data`).

Writes
    data/derived/dml_panel.parquet     one row per firm x cohort x year, unit flags (f_*) repeated
    data/derived/build_checks.txt      aggregate checks only, no row-level data

`unit_table(panel, k)` derives the firm x cohort table (post-minus-pre long difference, or
y(e+k) - y(e-1) for event time k) with `dml_cr.long_differences`, so static and dynamic
estimates use the same units and covariates.

Run:  python scripts/build_dml_dataset.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import dml_cr as dc  # noqa: E402

OUT_DIR = REPO / "data" / "derived"
OUT_PARQUET = OUT_DIR / "dml_panel.parquet"
OUT_CHECKS = OUT_DIR / "build_checks.txt"

FIRM_X = ["size", "book_lev", "mkt_lev", "mtb", "roa", "cash_at", "rd_at", "capx_at", "tang",
          "loss", "sales_growth", "age", "roa_vol", "maturity", "log_n_bonds", "log_volume"]
STATE_X = ["nw_tax_rate", "nw_unemp", "nw_gdp_growth", "nw_pre1990_cr", "n_states"]
X_RAW = FIRM_X + STATE_X                      # as in run_analysis.py
XC = [f"pre_{c}" for c in X_RAW]

N_UNITS, N_TREATED = 587, 402
EXPECTED_MISSING = {"pre_mtb": 22, "pre_sales_growth": 5, "pre_roa_vol": 2, "pre_roa": 1, "pre_tang": 1}
TEXAS_COHORT = 2006
THIN_MIN = 5            # thin cohort: min(treated, control) < THIN_MIN
THR_TREAT = 0.05        # threshold design: treated if share >= 5%
THR_CTRL = 0.01         # ... and low-exposure if 0 < share < 1%
WINDOW_PRE, WINDOW_POST = 5, 5   # event window [-5, +4]
GATE_COLS = ["y", "D", "share_Se", "T", "A"] + X_RAW


def data_dir() -> Path:
    d = os.environ.get("CR_DATA_DIR")
    return Path(d).expanduser().resolve() if d else (REPO.parent / "coauthor_data").resolve()


def read_delivered(ddir: Path) -> pd.DataFrame:
    return pd.read_csv(ddir / "cr_spreads_panel.csv", dtype={"gvkey": str}).rename(columns={"gvkey": "firm"})


def stack_from_pulls() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild stacks from the pulled inputs with Stefan's main-spec settings.
    Untested until the pulled files are delivered."""
    import run_analysis as ra
    panel, expo, _, policy = ra.load()
    ev = dc.load_events(REPO / "cr_events.csv", timing="enacted", drop_states=["NM"])
    st = dc.build_stack_frozen(panel, expo, policy, ev, pre=5, post=4, verbose=False)
    return st, expo.merge(ev[["state", "cohort"]], on="state", how="left")


def gate(st: pd.DataFrame, delivered: pd.DataFrame, check) -> None:
    """Rebuilt stacks must reproduce the delivered panel row for row on (unit, year)."""
    key = ["unit", "year"]
    a = st.sort_values(key).reset_index(drop=True)
    b = delivered.sort_values(key).reset_index(drop=True)
    check("gate: same (unit, year) rows", a[key].equals(b[key]), f"rebuilt={len(a)}, delivered={len(b)}")
    for c in GATE_COLS:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        ok = np.allclose(x, y, rtol=0, atol=1e-8, equal_nan=True)
        check(f"gate: {c} matches", ok, f"max|diff|={np.nanmax(np.abs(x - y)):.1e}")


def rule_b(u: pd.DataFrame, expo_coh: pd.DataFrame | None) -> pd.Series:
    """1 if the firm had a positive raw 10-K share, in any year before the unit's cohort (pre-enactment,
    so the rule does not condition on post-treatment footprint), in a state adopting before that cohort.
    NaN when the pulled exposure file is unavailable."""
    if expo_coh is None:
        return pd.Series(np.nan, index=u.index)
    e = expo_coh[(expo_coh.share > 0) & expo_coh.cohort.notna()][["firm", "year", "cohort"]]
    m = u[["unit", "firm", "cohort"]].merge(e, on="firm", suffixes=("", "_s"))
    hit = m[(m.cohort_s < m.cohort) & (m.year <= m.cohort - 1)].unit.unique()
    return u.unit.isin(hit).astype(float)


def unit_table(st: pd.DataFrame, k: int | None = None, base_k: int = -1) -> pd.DataFrame:
    """Firm x cohort table. k=None: post-minus-pre long difference; k=int: y(e+k) - y(e+base_k).
    Pre-period covariates are the same for every k. Unit columns of the panel are carried along."""
    ld = dc.long_differences(st, X_RAW, k=k, base_k=base_k, include_pre_y=True)
    carry = ["unit", "share_Se"] + [c for c in st.columns if c.startswith("f_") or c in ("n_pre", "n_post")]
    return ld.merge(st[carry].drop_duplicates("unit"), on="unit", how="left", validate="one_to_one")


def unit_frame() -> pd.DataFrame:
    """Unit table of the written panel with the column names the diagnostic scripts use:
    gvkey, cell (industry x cohort), prev_treated (rule A), ctrl_after_treated (rule A among controls)."""
    u = unit_table(pd.read_parquet(OUT_PARQUET))
    return u.assign(gvkey=u.firm, cell=u.industry.astype(str) + "_" + u.cohort.astype(str),
                    prev_treated=u.f_prev_treated, ctrl_after_treated=u.f_prev_treated * (1 - u.D))


def add_flags(st: pd.DataFrame, expo_coh: pd.DataFrame | None, check) -> pd.DataFrame:
    g = st.groupby("unit")
    check("share_Se constant within unit", int(g["share_Se"].nunique(dropna=False).max()) == 1)
    check("D constant within unit", int(g["D"].nunique().max()) == 1)
    obs = st[st.y.notna()]
    st = st.merge(pd.DataFrame({"n_pre": obs[obs.post == 0].groupby("unit").size(),
                                "n_post": obs[obs.post == 1].groupby("unit").size()})
                  .fillna(0).astype(int).reset_index(), on="unit", how="left")
    u = unit_table(st)
    check("dT > 0 <=> D == 1", bool(((u.dT > 0) == (u.D == 1)).all()))
    check("share_Se > 0 <=> D == 1", bool(((u.share_Se > 0) == (u.D == 1)).all()))

    f = pd.DataFrame({"unit": u.unit})
    cell = u.industry.astype(str) + "_" + u.cohort.astype(str)
    ft = u.firm.map(u.loc[u.D == 1].groupby("firm").cohort.min())
    f["f_prev_treated"] = (ft.notna() & (ft < u.cohort)).astype(int)        # rule A
    f["f_prev_exposed"] = rule_b(u, expo_coh)                                 # rule B
    f["f_headline"] = 1 - f.f_prev_treated
    f["f_thr_treat"] = (u.share_Se >= THR_TREAT).astype(int)
    f["f_thr_ctrl"] = ((u.share_Se > 0) & (u.share_Se < THR_CTRL)).astype(int)
    f["f_balanced"] = ((u.n_pre == WINDOW_PRE) & (u.n_post == WINDOW_POST)).astype(int)
    f["f_texas_cohort"] = (u.cohort == TEXAS_COHORT).astype(int)
    for tag, keep in [("all", np.ones(len(u), bool)), ("headline", f.f_headline.eq(1).to_numpy())]:
        var = u[keep].groupby(cell[keep]).D.nunique().eq(2)
        f[f"f_cell_var_{tag}"] = (cell.map(var).fillna(False).astype(bool) & keep).astype(int)
        cc = u[keep].groupby("cohort").D.agg(["sum", "count"])
        thin = cc.index[np.minimum(cc["sum"], cc["count"] - cc["sum"]) < THIN_MIN]
        f[f"f_thin_cohort_{tag}"] = u.cohort.isin(thin).astype(int)
    return st.merge(f, on="unit", how="left", validate="many_to_one")


def build() -> tuple[pd.DataFrame, list[str]]:
    checks: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        assert ok, f"{name} {detail}"

    ddir = data_dir()
    delivered = read_delivered(ddir)
    expo_coh = None
    if (REPO / "firm_panel.csv").exists() and (REPO / "exposure_10k.csv").exists():
        st, expo_coh = stack_from_pulls()
        gate(st, delivered, check)
        checks.append("source: rebuilt from pulled inputs (gate passed)")
    else:
        st = delivered
        checks.append("source: delivered stacked panel (pulled inputs absent: gate and rule B skipped)")

    st = add_flags(st, expo_coh, check)
    u = unit_table(st)
    check("units == 587", len(u) == N_UNITS, f"n={len(u)}")
    check("treated == 402", int(u.D.sum()) == N_TREATED, f"n={int(u.D.sum())}")
    miss = {c: int(u[c].isna().sum()) for c in XC if u[c].isna().any()}
    check("missing pre_ counts match README", miss == EXPECTED_MISSING, str(miss))

    ld_path = ddir / "cr_spreads_longdiff.csv"
    if ld_path.exists():
        ref = pd.read_csv(ld_path, dtype={"gvkey": str}).set_index("unit")
        m = u.set_index("unit").loc[ref.index]
        for c in ["dY", "dT", "dA", "pre_y"] + XC:
            d = float(np.nanmax(np.abs(m[c].to_numpy(float) - ref[c].to_numpy(float))))
            same_na = bool((m[c].isna().to_numpy() == ref[c].isna().to_numpy()).all())
            check(f"{c} equals delivered long-diff file", d < 1e-8 and same_na, f"max|diff|={d:.1e}")
    return st, checks


def summary(st: pd.DataFrame) -> list[str]:
    u = unit_table(st)
    lines = [f"panel rows={len(st)}  units={len(u)}  treated={int(u.D.sum())}  firms={u.firm.nunique()}  "
             f"cohorts={u.cohort.nunique()}", "unit flag counts (all / D=1 / D=0):"]
    for c in [c for c in u.columns if c.startswith("f_")]:
        s = u[c]
        lines.append(f"  {c:22s} " + ("n/a (needs pulled exposure)" if s.isna().all() else
                     f"{int(s.sum()):4d} / {int(s[u.D == 1].sum()):4d} / {int(s[u.D == 0].sum()):4d}"))
    h = u[u.f_headline == 1]
    lines.append(f"  headline: units={len(h)} treated={int(h.D.sum())} controls={int((h.D == 0).sum())}; "
                 f"treated in cells without controls={int(((h.D == 1) & (h.f_cell_var_headline == 0)).sum())}; "
                 f"thin cohorts={sorted(h.loc[h.f_thin_cohort_headline == 1, 'cohort'].unique().tolist())}")
    lines.append("  units with an outcome at event time k: " + ", ".join(
        f"{k}:{st[(st.rel_time == k) & st.y.notna()].unit.nunique()}" for k in range(-5, 5)))
    return lines


def main() -> None:
    st, checks = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    st.to_parquet(OUT_PARQUET, index=False)
    text = "\n".join(["# build_dml_dataset.py checks (aggregates only)", *checks, "", *summary(st)]) + "\n"
    OUT_CHECKS.write_text(text)
    print(text)
    print(f"wrote {OUT_PARQUET.relative_to(REPO)} and {OUT_CHECKS.relative_to(REPO)}")


if __name__ == "__main__":
    main()
