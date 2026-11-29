"""Checks for the dose-response helpers in dml_analysis.py.  Run:  python scripts/test_dose_response.py

1. plr_multi with one treatment reproduces dml_cr.plr (theta and SE) on the headline sample.
2. plr_multi with two treatments recovers a known level and slope on synthetic data.
3. dose_bins cuts terciles within cohort, pools cohorts too small for three bins, leaves controls unbinned.
4. bin_gap's phi embedding gives the subsample SE (the rescaling used by dml_cr.subgroup_diff).
5. dml_cr.cluster_se(phi, firm) reproduces the SE that dr_did_att (one repetition) and plr_multi (one and two
   treatments, each repetition) report, and plr_multi's two-treatment phi equals an independently built
   cluster sandwich. These are the influence functions bin_att's gap SE and implied_att combine.
Prints aggregates only.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dml_analysis as da  # noqa: E402
import dml_cr as dc  # noqa: E402

warnings.filterwarnings("ignore")


def test_plr_multi_matches_plr():
    ld = da.unit_table(da.sample(da.load_panel(), "headline"))
    for learner in ("logit", "auto"):
        ref = dc.plr(ld, da.XC, treat="dT", learner=learner, n_folds=5, n_rep=2, seed=0)
        new = da.plr_multi(ld, ["dT"], learner=learner, n_folds=5, n_rep=2, seed=0)
        assert abs(ref["theta"] - new["theta"]["dT"]) < 1e-10, (learner, ref["theta"], new["theta"])
        assert abs(ref["se"] - new["se"]["dT"]) < 1e-10, (learner, ref["se"], new["se"])
    print("1 PASS plr_multi(one treatment) == dml_cr.plr to 1e-10 (logit, auto; 2 reps)")


def test_plr_multi_recovers_level_and_slope():
    rng = np.random.default_rng(1)
    n = 3000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    D = (rng.uniform(size=n) < 1 / (1 + np.exp(-x1))).astype(int)
    dose = np.where(D == 1, np.exp(0.5 * x2 + rng.normal(scale=.5, size=n)), 0.0)
    mu = dose[D == 1].mean()
    C = D * (dose - mu)
    y = 0.10 * D - 0.04 * C + 0.5 * x1 + 0.3 * x2 + rng.normal(scale=.3, size=n)
    ld = pd.DataFrame({"x1": x1, "x2": x2, "D": D, "C": C, "dY": y, "firm": np.arange(n),
                       "industry": 1, "cohort": 1})
    r = da.plr_multi(ld, ["D", "C"], learner="ols", x_cols=["x1", "x2"], n_rep=2)
    assert abs(r["theta"]["D"] - 0.10) < 3 * r["se"]["D"], r
    assert abs(r["theta"]["C"] + 0.04) < 3 * r["se"]["C"], r
    print(f"2 PASS level {r['theta']['D']:.3f} ({r['se']['D']:.3f}) vs 0.10; "
          f"slope {r['theta']['C']:.3f} ({r['se']['C']:.3f}) vs -0.04")


def test_dose_bins():
    rng = np.random.default_rng(0)
    cohorts = np.r_[np.repeat(2006, 30), np.repeat(2011, 12), np.repeat(2018, 4), np.repeat(2015, 5)]
    D = np.r_[np.ones(46, int), np.zeros(5, int)]
    ld = pd.DataFrame({"cohort": cohorts, "D": D, "dose": np.where(D == 1, rng.uniform(size=51), 0)})
    b, group = da.dose_bins(ld, "dose", within=True)
    assert b[ld.D == 0].isna().all()
    assert (group[ld.cohort == 2018] == "pooled").all()            # 4 treated < 3 bins x 3
    for c in (2006, 2011):
        s = ld[(ld.cohort == c)].assign(b=b)
        assert s.groupby("b").dose.max().is_monotonic_increasing
        assert s.b.value_counts().min() >= s.b.value_counts().max() - 1
    print("3 PASS dose_bins: within-cohort terciles, small cohorts pooled, controls unbinned")


def test_phi_embedding():
    rng = np.random.default_rng(0)
    G = np.repeat(np.arange(100), 3)
    phi_sub = rng.normal(size=150)
    keep = np.zeros(300, bool)
    keep[rng.choice(300, 150, replace=False)] = True
    full = np.zeros(300)
    full[keep] = phi_sub * 300 / 150
    assert abs(dc.cluster_se(full, G) - dc.cluster_se(phi_sub, G[keep])) < 1e-12
    print("4 PASS phi embedding preserves the subsample clustered SE")


def _sim_clustered(n_firms=300, per=3, seed=2):
    rng = np.random.default_rng(seed)
    firm = np.repeat(np.arange(n_firms), per)
    n = len(firm)
    fe = rng.normal(size=n_firms)[firm]
    x1, x2 = rng.normal(size=n) + .5 * fe, rng.normal(size=n)
    D = (rng.uniform(size=n) < 1 / (1 + np.exp(-x1))).astype(int)
    dose = np.where(D == 1, np.exp(0.5 * x2 + rng.normal(scale=.5, size=n)), 0.0)
    C = D * (dose - dose[D == 1].mean())
    y = 0.10 * D - 0.04 * C + 0.5 * x1 + 0.3 * x2 + fe + rng.normal(scale=.3, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "D": D, "C": C, "dY": y, "firm": firm, "industry": 1, "cohort": 1})


def test_phi_reproduces_reported_se():
    ld = _sim_clustered()
    G = ld.firm.to_numpy()
    a = dc.dr_did_att(ld, ["x1", "x2"], learner="ols", n_folds=5, n_rep=1, seed=0, return_phi=True)
    assert abs(dc.cluster_se(a["phi"], G) - a["se"]) < 1e-10, (dc.cluster_se(a["phi"], G), a["se"])
    for treats in (["D"], ["D", "C"]):
        reps = da.plr_multi(ld, treats, learner="ols", x_cols=["x1", "x2"], n_rep=3, return_reps=True)["reps"]
        for rp in reps:
            for j in range(len(treats)):
                assert abs(dc.cluster_se(rp["phi"][:, j], G) - rp["se"][j]) < 1e-10, (treats, j)
    # independent cluster sandwich for the two-treatment model, same folds and learner (first repetition)
    X, Y, T = dc.design_matrix(ld, ["x1", "x2"]), ld.dY.to_numpy(float), ld[["D", "C"]].to_numpy(float)
    folds = dc.group_folds(G, 5, np.random.default_rng(0))
    reg = dc.make_learners("ols", 0)[0]
    lh, mh = np.zeros(len(Y)), np.zeros_like(T)
    for f in range(5):
        tr, te = folds != f, folds == f
        lh[te] = dc.clone(reg).fit(X[tr], Y[tr]).predict(X[te])
        for j in range(2):
            mh[te, j] = dc.clone(reg).fit(X[tr], T[tr, j]).predict(X[te])
    V, u = T - mh, Y - lh
    th = np.linalg.solve(V.T @ V, V.T @ u)
    score = pd.DataFrame(V * (u - V @ th)[:, None]).groupby(G).sum().to_numpy()
    Ainv = np.linalg.inv(V.T @ V)
    se_sw = np.sqrt(np.diag(Ainv @ score.T @ score @ Ainv))
    r0 = da.plr_multi(ld, ["D", "C"], learner="ols", x_cols=["x1", "x2"], n_rep=1, return_reps=True)["reps"][0]
    assert np.allclose(r0["theta"], th, atol=1e-10) and np.allclose(r0["se"], se_sw, atol=1e-10), (r0["se"], se_sw)
    print(f"5 PASS cluster_se(phi) == reported SE (dr_did_att; plr_multi J=1, J=2, 3 reps) and == "
          f"independent sandwich ({se_sw[0]:.4f}, {se_sw[1]:.4f}) to 1e-10")


if __name__ == "__main__":
    test_dose_bins()
    test_phi_embedding()
    test_plr_multi_recovers_level_and_slope()
    test_plr_multi_matches_plr()
    test_phi_reproduces_reported_se()
