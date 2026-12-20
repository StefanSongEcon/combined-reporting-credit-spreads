"""Event study and joint pre-trend test on the later-adoption-excluded sample (full exposure file).

Estimator: control_sets.fit (dml_cr.dr_did_att, RF nuisances, 5 firm-grouped folds, 10 reps, seed 0), one fit per
event year k against k = -1. Joint test of leads k = -5..-2: Wald with the firm-clustered covariance of the leads,
built from each fit's influence functions (firm sums, averaged over repetitions).
Samples: all treated (clean sample), excluded, excluded without the 2006 Texas cohort.
"""
import sys, time
import numpy as np, pandas as pd
from scipy import stats
import control_sets as cs, dml_analysis as da
import extend_later_othertax as ex
from build_dml_dataset import XC, unit_table

OUT = cs.REPO / "results" / "es_later_full"
OUT.mkdir(parents=True, exist_ok=True)
KS = [-5, -4, -3, -2, 0, 1, 2, 3, 4]
LEADS = [-5, -4, -3, -2]


def samples(panel):
    st = da.sample(panel, "headline")
    lat = ex.later_full(ex.frozen_shares())
    treated = st.drop_duplicates("unit").set_index("unit").D == 1
    bad = [u for u in treated.index[treated] if lat.get(u, 0.0) > 1e-9]
    exc = st[~st.unit.isin(bad)]
    return {"all_treated": st, "excluded": exc, "excluded_noTX": exc[exc.cohort != 2006]}


def firm_vec(r):
    return pd.DataFrame(r["phi"] / len(r["phi"])).groupby(r["firm"]).sum().mean(axis=1)


def main():
    panel = da.load_panel()
    rows, tests = [], []
    for name, st in samples(panel).items():
        fits = {}
        for k in KS:
            ld = unit_table(st, k=k)
            nt = int(ld.D.sum())
            if min(nt, len(ld) - nt) < 5:
                rows.append({"sample": name, "k": k, "n": len(ld), "treated": nt}); continue
            t0 = time.time()
            r = cs.fit(ld, list(XC))
            fits[k] = r
            rows.append({"sample": name, "k": k, "theta": r["theta"], "se": r["se"], "n": len(ld), "treated": nt})
            print(f"{name} k={k:+d}: {r['theta']:+.3f} ({r['se']:.3f}) n={len(ld)} treated={nt} [{time.time()-t0:.0f}s]",
                  flush=True)
        L = [k for k in LEADS if k in fits]
        F = pd.concat([firm_vec(fits[k]) for k in L], axis=1).fillna(0.0)
        th = np.array([fits[k]["theta"] for k in L])
        se = np.array([fits[k]["se"] for k in L])
        C = F.T.to_numpy() @ F.to_numpy()
        sd = np.sqrt(np.diag(C))
        V = C / np.outer(sd, sd) * np.outer(se, se)        # correlation from phi, scale from reported SEs
        W = float(th @ np.linalg.solve(V, th))
        tests.append({"sample": name, "leads": str(L), "wald": W, "df": len(L), "p": 1 - stats.chi2.cdf(W, len(L))})
        print(f"{name}: joint pre-trend chi2({len(L)}) = {W:.2f}, p = {tests[-1]['p']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "event_study.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "pretrend_tests.csv", index=False)


if __name__ == "__main__":
    main()
