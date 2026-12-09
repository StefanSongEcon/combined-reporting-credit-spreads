"""Estimates the effect on spreads under eleven control sets and four sample rules, and the noise of such comparisons.

Question  How do the estimates move when one group of controls is dropped, when all are dropped, when the
          pre-period spread is added, or when firms exposed to a later adoption leave the sample?
Reads     data/derived/dml_panel.parquet (scripts/build_dml_dataset.py)
Writes    data/derived/controls/*.npz   row-level influence functions, git-ignored
Run       python scripts/control_sets.py [row ...]   (default: every row and placebo draw; about 2 hours in one
          process; give disjoint rows to several processes to run in parallel; finished fits are skipped)

Targets   k2, k3, k4: log spread in year 2, 3, 4 minus the year before enactment; the pooled effect is the equal-weight
          mean of the three, each over the units observed that year. avg: post-period mean minus pre-period mean.
Estimator dml_cr.dr_did_att, unchanged: 5 firm-grouped folds, 10 repetitions, seed 0, random forests for both nuisance
          models in every row, so that only the controls vary.
Placebo   A copy of a real group of controls, with its rows permuted jointly across units, is added to the current set.
          It carries no information, so the true change in the target is zero; what is left is estimation noise.
Later     later_none, later_5pct: drop treated units with any, or more than 5%, frozen footprint in states that adopt
adoption  after the unit's own cohort, up to its last observed year (at most year 4). dml_cr.build_stack_frozen already
          requires zero of this footprint for control units. later_by_year: for year k, drop treated units with any
          such footprint in states that have adopted by year k, so that being kept does not depend on leaving the data
          after year k; it has no average effect. later_cohort: drop units of either group whose firm is
          treated in a later cohort; it uses footprint measured up to that later cohort.
"""
from __future__ import annotations

import hashlib
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import dml_analysis as da  # noqa: E402  (registers the fixed-pair learner kinds)
import dml_cr as dc  # noqa: E402
from build_dml_dataset import OUT_PARQUET, X_RAW, XC, unit_table  # noqa: E402

CACHE = REPO / "data" / "derived" / "controls"
LEARNER, N_FOLDS, N_REP, SEED = "m=rf,l=rf", 5, 10, 0
TARGETS = {"k2": 2, "k3": 3, "k4": 4, "avg": None}
WINDOW_POST = 4
GROUPS = {"accounting": ["size", "book_lev", "roa", "cash_at", "rd_at", "capx_at", "tang", "loss", "sales_growth", "age",
                         "roa_vol"],
          "market": ["mkt_lev", "mtb"],
          "maturity": ["maturity"],
          "liquidity": ["log_n_bonds", "log_volume"],
          "state_economy": ["nw_unemp", "nw_gdp_growth"],
          "state_tax": ["nw_tax_rate"],
          "optional": ["nw_pre1990_cr", "n_states"],
          "industry": []}                     # industry dummies, added by dml_cr.design_matrix
# sample rules, with the largest later footprint kept
SAMPLE_ROWS = {"later_cohort": None, "later_none": 0.0, "later_by_year": 0.0, "later_5pct": 0.05}
ROWS = ["current", *(f"drop_{g}" for g in GROUPS), "none", "plus_pre_spread", *SAMPLE_ROWS]
PLACEBOS = [f"placebo_{g}_{i:02d}" for g in ("liquidity", "accounting") for i in range(10)]
AUTO = ["current", "plus_pre_spread"]         # refitted with the published learner choice, as a reproduction check


def later_units(panel: pd.DataFrame) -> set:
    """Units of either group whose firm is treated in a cohort c' with c < c' <= c + 4."""
    u = unit_table(panel)
    treated = u[u.D == 1].groupby("firm").cohort.apply(set).to_dict()
    flag = [any(c < c2 <= c + WINDOW_POST for c2 in treated.get(f, ())) for f, c in zip(u.firm, u.cohort)]
    return set(u.unit[np.asarray(flag, bool)])


def later_footprint(st: pd.DataFrame) -> pd.Series:
    """Frozen footprint of each unit in states that adopt after its cohort, up to its last observed year. A is the
    frozen footprint in all states that have adopted by the year, share_Se the part in the unit's own cohort, and
    clean units have none in earlier adopters. A is zero for control units, whose later footprint is zero."""
    p = st[st.post == 1]
    return (p.A - p.share_Se).groupby(p.unit).max()


def row_targets(row: str) -> list[str]:
    return [t for t in TARGETS if not (row == "later_by_year" and t == "avg")]


def tables(panel: pd.DataFrame, row: str, target: str) -> pd.DataFrame:
    """Unit table of one target for one row, on the clean-unit sample."""
    st = da.sample(panel, "headline")
    if row == "later_cohort":
        st = st[~st.unit.isin(later_units(panel))]
    elif row in SAMPLE_ROWS:
        f = later_footprint(st[st.rel_time <= TARGETS[target]] if row == "later_by_year" else st)
        st = st[~st.unit.isin(f.index[f > SAMPLE_ROWS[row] + 1e-9])]
    ld = unit_table(st, k=TARGETS[target])
    if row.startswith("placebo_"):
        _, group, draw = row.split("_")
        base = unit_table(st).sort_values("unit")
        perm = np.random.default_rng(1000 + int(draw)).permutation(len(base))
        cols = [f"pre_{c}" for c in GROUPS[group]]
        copy = base[cols].iloc[perm].set_axis([f"plc_{c}" for c in cols], axis=1).set_axis(base.unit.to_numpy())
        ld = ld.join(copy, on="unit", validate="one_to_one")
    return ld


def spec(ld: pd.DataFrame, row: str) -> tuple[pd.DataFrame, list[str]]:
    """Unit table and covariate list of a row. Cohort dummies stay in every row; a constant industry has no dummies."""
    x = list(XC)
    if row.startswith("drop_"):
        x = [c for c in x if c not in {f"pre_{m}" for m in GROUPS[row[5:]]}]
    elif row == "none":
        x = []
    elif row == "plus_pre_spread":
        x = x + ["pre_y"]
    elif row.startswith("placebo_"):
        x = x + [c for c in ld if c.startswith("plc_")]
    if row in ("drop_industry", "none"):
        ld = ld.assign(industry="all")
    return ld, x


def fit(ld: pd.DataFrame, x_cols: list[str], learner: str = LEARNER, n_rep: int = N_REP) -> dict:
    """dr_did_att, keeping every repetition's estimate, SE and influence function. They are recorded from the
    arguments the estimator passes to its own helpers, so the estimator code runs unchanged."""
    phis, kept = [], {}
    cse, agg = dc.cluster_se, dc._median_aggregate

    def rec_cse(phi, groups):
        phis.append(np.array(phi, float))
        return cse(phi, groups)

    def rec_agg(thetas, ses):
        kept.update(thetas=np.array(thetas, float), ses=np.array(ses, float))
        return agg(thetas, ses)

    dc.cluster_se, dc._median_aggregate = rec_cse, rec_agg
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = dc.dr_did_att(ld, x_cols, learner=learner, n_folds=N_FOLDS, n_rep=n_rep, seed=SEED)
    finally:
        dc.cluster_se, dc._median_aggregate = cse, agg
    assert len(phis) == n_rep == len(kept["thetas"])
    return {"unit": ld.unit.to_numpy(str), "firm": ld.firm.to_numpy(str), "phi": np.column_stack(phis), **kept,
            "theta": r["theta"], "se": r["se"], "auc_m": r["auc_m"], "r2_l0": r["r2_l0"],
            "share_at_bounds": r["share_m_at_bounds"], "ess_controls": da.ess_controls(r["m_hat"], ld.D.to_numpy(int))}


def stamp() -> str:
    """Fingerprint of everything a fit depends on; the report refuses fits with another one."""
    h = hashlib.md5()
    for f in (OUT_PARQUET, REPO / "dml_cr.py", REPO / "scripts" / "dml_analysis.py", Path(__file__)):
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def main(rows: list[str]) -> None:
    unknown = set(rows) - set(ROWS + PLACEBOS)
    assert not unknown, f"unknown rows: {unknown}"
    CACHE.mkdir(parents=True, exist_ok=True)
    panel, s = da.load_panel(), stamp()
    for row in rows or ROWS + PLACEBOS:
        jobs = [(t, LEARNER, f"{row}__{t}") for t in row_targets(row)]
        if row in AUTO:
            jobs.append(("avg", "auto", f"{row}__avg_auto"))
        for target, learner, name in jobs:
            f = CACHE / f"{name}.npz"
            if f.exists() and str(np.load(f)["stamp"]) == s:
                continue
            t0 = time.time()
            r = fit(*spec(tables(panel, row, target), row), learner=learner)
            np.savez(f, stamp=s, **r)
            print(f"{name}: done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
