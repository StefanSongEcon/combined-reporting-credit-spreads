"""Smoke test for the cr-dml environment and the DML dataset.

(a) dY ~ D | industry x cohort cell FE, CRV1 by gvkey, reproduces 0.1426 (4 dp)
(b) doubleml DoubleMLDID (observational, normalized) with dml_cr's firm-grouped folds and
    deterministic ridge / L2-logit learners matches dml_cr.dr_did_att(learner="logit", n_rep=1)
(c) no gvkey spans two folds (in the splits doubleml actually used)
(d) dml_cr.dr_did_att(learner="auto", n_rep=10) logged beside the base-env 0.1271, not asserted
    (the value depends on the scikit-learn version)
All checks use the delivered 587 units (no headline filter).

Run after build_dml_dataset.py:  python scripts/smoke_test.py
Prints aggregates only and writes data/derived/smoke_test.txt.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import dml_cr as dc  # noqa: E402
from build_dml_dataset import OUT_DIR, XC, unit_frame  # noqa: E402

# scikit-learn 1.9 FutureWarnings from dml_cr's LogisticRegressionCV(penalty=...) are expected noise here
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

PAPER_OLS = 0.1426
BASE_ENV_AUTO = 0.1271      # Stefan's base env, coauthor_data/README.md
TOL_DML = 1e-6
LINES: list[str] = []


def log(msg: str) -> None:
    LINES.append(msg)
    print(msg)


def versions() -> None:
    import doubleml, pyfixest, sklearn
    log(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | "
        f"scikit-learn {sklearn.__version__} | pyfixest {pyfixest.__version__} | doubleml {doubleml.__version__}")


def test_ols(df: pd.DataFrame) -> None:
    import pyfixest as pf
    fit = pf.feols("dY ~ D | cell", data=df, vcov={"CRV1": "gvkey"})
    b, se = float(fit.coef()["D"]), float(fit.se()["D"])
    log(f"(a) OLS dY~D | cell, CRV1 gvkey: beta={b:.6f} se={se:.6f} (paper {PAPER_OLS})")
    assert round(b, 4) == PAPER_OLS, b


def assert_folds_within_firm(smpls, G: np.ndarray) -> None:
    fold_of = np.full(len(G), -1)
    for f, (_, test) in enumerate(smpls):
        assert (fold_of[test] == -1).all(), "row in two test folds"
        fold_of[test] = f
    assert (fold_of >= 0).all(), "row in no test fold"
    for f, (train, test) in enumerate(smpls):
        assert np.array_equal(np.sort(train), np.flatnonzero(fold_of != f)), "train != complement of test"
    span = pd.Series(fold_of).groupby(G).nunique()
    assert int(span.max()) == 1, "gvkey spans two folds"
    log(f"(c) PASS  {len(smpls)} folds, {len(span)} firms, no gvkey spans two folds")


def test_doubleml(ld: pd.DataFrame, df: pd.DataFrame) -> None:
    import doubleml as dml
    x_cols = XC
    X = dc.design_matrix(ld, x_cols)
    log(f"    design matrix (21 pre-period covariates, missing flags, industry and cohort dummies): {X.shape}")
    Y, D, G = ld["dY"].to_numpy(float), ld["D"].to_numpy(int), ld["firm"].to_numpy()

    ref = dc.dr_did_att(ld, x_cols, learner="logit", n_rep=1, n_folds=5, seed=0, trim=0.01,
                        normalized=True, return_phi=True)
    folds = dc.group_folds(G, 5, np.random.default_rng(0))   # first draw inside dr_did_att(seed=0)
    smpls = [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in range(5)]

    data = dml.DoubleMLDIDData.from_arrays(x=X, y=Y, d=D) if hasattr(dml, "DoubleMLDIDData") \
        else dml.DoubleMLData.from_arrays(x=X, y=Y, d=D)
    reg, clf = dc.make_learners("logit", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        m = dml.DoubleMLDID(data, ml_g=reg, ml_m=clf, n_folds=5, n_rep=1, score="observational",
                            in_sample_normalization=True, clipping_threshold=0.01,
                            draw_sample_splitting=False)
    m.set_sample_splitting(smpls)
    m.fit()
    theta = float(m.coef[0])
    psi = m.psi[:, 0, 0]
    psi_a = m.psi_elements["psi_a"][:, 0, 0]
    se_cl = dc.cluster_se(psi, G) / abs(float(np.mean(psi_a)))
    diff = theta - ref["theta"]
    log(f"(b) doubleml DoubleMLDID theta={theta:.10f}  dml_cr logit theta={ref['theta']:.10f}  diff={diff:.2e}")
    log(f"    firm-clustered SE: doubleml psi {se_cl:.6f} | dml_cr phi {ref['se']:.6f} | doubleml iid .se {float(m.se[0]):.6f}")
    log("    (SEs differ by construction: psi - phi = th0*(D/p - wc/mean(wc)), mean zero but not rowwise zero)")
    assert abs(diff) < TOL_DML, diff
    used = m.smpls[0]
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(used, smpls))
    assert_folds_within_firm(used, G)


def test_auto(ld: pd.DataFrame) -> None:
    r = dc.dr_did_att(ld, XC, learner="auto", n_rep=10)
    log(f"(d) dml_cr.dr_did_att auto, 5 folds x 10 reps: theta={r['theta']:.4f} se={r['se']:.4f} "
        f"learners={r['learners']} | base env {BASE_ENV_AUTO} (not asserted)")


def main() -> None:
    versions()
    df = unit_frame()                                 # all 587 delivered units; `firm` == `gvkey` (str)
    ld = df
    test_ols(df)
    test_doubleml(ld, df)
    test_auto(ld)
    (OUT_DIR / "smoke_test.txt").write_text("\n".join(LINES) + "\n")
    print("ALL ASSERTS PASS")


if __name__ == "__main__":
    main()
