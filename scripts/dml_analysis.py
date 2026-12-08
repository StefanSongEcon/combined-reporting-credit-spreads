"""Analysis helpers for notebooks/analysis.ipynb: learner grid, diagnostics, samples, dynamic ATT(k).

All estimators are `dml_cr.dr_did_att` (DR-DiD ATT, Hajek-normalised, firm-grouped cross-fitting,
firm-clustered SE, median over repetitions) and `dml_cr.plr` (partially linear slope on the dose dT,
descriptive only). This module adds learner kinds to `dml_cr.make_learners`:

    ols    OLS outcome / unpenalised logit propensity
    ridge  RidgeCV / L2-logit (alias of dml_cr's "logit")
    lasso  LassoCV / L1-logit (dml_cr's version passes `n_alphas`, removed in scikit-learn 1.9)
    rf, gbm, auto: unchanged from dml_cr

Functions return aggregates only.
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
from build_dml_dataset import OUT_PARQUET, X_RAW, XC, unit_table  # noqa: E402

LEARNERS = ["ols", "ridge", "lasso", "rf", "gbm", "auto"]
LEARNER_LABEL = {"ols": "OLS / logit", "ridge": "Ridge / L2-logit", "lasso": "Lasso / L1-logit",
                 "rf": "Random forest", "gbm": "Boosted trees (HGB)", "auto": "Auto (best OOF fit)"}
_DC_MAKE_LEARNERS = dc.make_learners


def make_learners(kind: str = "gbm", seed: int = 0):
    from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "ols":
        return (make_pipeline(StandardScaler(), LinearRegression()),
                make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=10000)))
    if kind == "lasso":
        return (make_pipeline(StandardScaler(), LassoCV(alphas=50, cv=5, max_iter=20000, random_state=seed)),
                make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=20, cv=5, l1_ratios=(1.0,), solver="saga",
                                                                     max_iter=5000, random_state=seed)))
    if kind.startswith("m="):             # fixed pair, e.g. "m=ridge,l=rf": propensity from m, outcome from l
        km, kl = (part.split("=")[1] for part in kind.split(","))
        return make_learners(kl, seed)[0], make_learners(km, seed)[1]
    if kind == "ridge":
        kind = "logit"
    return _DC_MAKE_LEARNERS(kind, seed)


def pair_kind(chosen: str) -> str:
    """dr_did_att's modal choice 'm:rf/l:gbm' -> fixed-pair kind 'm=rf,l=gbm'."""
    m, l = (part.split(":")[1] for part in chosen.split("/"))
    return f"m={m},l={l}"


dc.make_learners = make_learners      # dr_did_att and plr look the function up at call time


# ---------------------------------------------------------------- data and samples
def load_panel() -> pd.DataFrame:
    return pd.read_parquet(OUT_PARQUET)


SAMPLES = {
    # name: (description, unit filter on the panel)
    "headline": ("Drops firms treated in an earlier cohort (rule A)", lambda p: p.f_headline == 1),
    "delivered": ("All 587 delivered units", lambda p: p.f_headline.notna()),
    "thr_treat": ("Headline; treated only if exposure share >= 5%",
                  lambda p: (p.f_headline == 1) & ((p.D == 0) | (p.f_thr_treat == 1))),
    "drop_texas": ("Headline without the 2006 (Texas) cohort",
                   lambda p: (p.f_headline == 1) & (p.f_texas_cohort == 0)),
    "rule_b": ("Drops firms exposed to an earlier adopter in any 10-K year (rule B)",
               lambda p: p.f_prev_exposed == 0),
}


def sample(panel: pd.DataFrame, name: str) -> pd.DataFrame:
    return panel[SAMPLES[name][1](panel)]


# ---------------------------------------------------------------- estimation
def ess_controls(m_hat: np.ndarray, D: np.ndarray, trim: float = 0.01) -> float:
    """Kish effective sample size of the ATT control weights m/(1-m) (clipped as in dr_did_att)."""
    m = np.clip(m_hat[D == 0], trim, 1 - trim)
    w = m / (1 - m)
    return float(w.sum() ** 2 / (w ** 2).sum())


def fit_one(ld: pd.DataFrame, learner: str, n_folds: int = 5, n_rep: int = 10, seed: int = 0,
            with_plr: bool = True) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = dc.dr_did_att(ld, XC, learner=learner, n_folds=n_folds, n_rep=n_rep, seed=seed)
        p = dc.plr(ld, XC, learner=learner, n_folds=n_folds, n_rep=n_rep, seed=seed) if with_plr else {}
    D = ld.D.to_numpy(int)
    m = r["m_hat"]
    return {"learner": learner, "theta": r["theta"], "se": r["se"], "t": r["t"],
            "ci_lo": r["theta"] - 1.96 * r["se"], "ci_hi": r["theta"] + 1.96 * r["se"],
            "r2_l0": r["r2_l0"],
            "r2_mD": 1 - np.mean((D - m) ** 2) / np.var(D),      # Brier skill score, rep-averaged OOF m
            "logloss_m": r["logloss_m"], "auc_m": r["auc_m"],
            "clipped_share": r["share_m_at_bounds"], "ess_controls": ess_controls(m, D),
            "plr_theta": p.get("theta", np.nan), "plr_se": p.get("se", np.nan),
            "r2_l": p.get("r2_l", np.nan), "r2_mT": p.get("r2_m", np.nan),
            "chosen": r["learners"], "m_hat": m, "n_units": r["n_units"], "n_treated": r["n_treated"],
            "n_controls": r["n_units"] - r["n_treated"], "n_firms": r["n_firms"]}


def learner_grid(ld: pd.DataFrame, learners=LEARNERS, **kw) -> pd.DataFrame:
    """One row per learner; out.attrs["m_hat"][learner] holds the repetition-averaged OOF propensity."""
    rows = [fit_one(ld, k, **kw) for k in learners]
    out = pd.DataFrame([{a: b for a, b in r.items() if a != "m_hat"} for r in rows]).set_index("learner")
    out.attrs["m_hat"] = {r["learner"]: r["m_hat"] for r in rows}
    return out


def robustness(panel: pd.DataFrame, learner: str = "auto", names=None, **kw) -> pd.DataFrame:
    rows = []
    for name in names or list(SAMPLES):
        sub = sample(panel, name)
        if sub.empty:
            rows.append({"sample": name, "description": SAMPLES[name][0] + " [needs pulled exposure file]"})
            continue
        r = fit_one(unit_table(sub), learner, **kw)
        r.pop("m_hat")
        rows.append({"sample": name, "description": SAMPLES[name][0], **r})
    return pd.DataFrame(rows).set_index("sample")


def dynamic_att(st: pd.DataFrame, learner: str = "auto", ks=range(-5, 5), base_k: int = -1,
                n_folds: int = 5, n_rep: int = 10, seed: int = 0) -> pd.DataFrame:
    """ATT(k) on y(e+k) - y(e+base_k), every unit observed at both k and base_k; same covariates as the
    static estimate. Rows for k with fewer than 2 treated or 2 control units are left empty."""
    rows = []
    for k in ks:
        if k == base_k:
            rows.append({"k": k, "theta": 0.0, "se": 0.0, "n_units": np.nan, "n_treated": np.nan})
            continue
        ld = unit_table(st, k=k, base_k=base_k)
        nt = int(ld.D.sum())
        if min(nt, len(ld) - nt) < 2:
            rows.append({"k": k, "theta": np.nan, "se": np.nan, "n_units": len(ld), "n_treated": nt})
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = dc.dr_did_att(ld, XC, learner=learner, n_folds=n_folds, n_rep=n_rep, seed=seed)
        rows.append({"k": k, "theta": r["theta"], "se": r["se"], "n_units": r["n_units"], "n_treated": nt,
                     "clipped_share": r["share_m_at_bounds"], "ess_controls": ess_controls(r["m_hat"], ld.D.to_numpy(int))})
    out = pd.DataFrame(rows)
    out["n_controls"] = out.n_units - out.n_treated
    out["ci_lo"], out["ci_hi"] = out.theta - 1.96 * out.se, out.theta + 1.96 * out.se
    return out


def n_by_k_cohort(st: pd.DataFrame, ks=range(-5, 5), base_k: int = -1) -> pd.DataFrame:
    """Treated / control units entering ATT(k), by cohort: unit observed at both k and base_k."""
    obs = st[st.y.notna()]
    has_base = set(obs.loc[obs.rel_time == base_k, "unit"])
    rows = []
    for k in ks:
        u = obs[(obs.rel_time == k) & obs.unit.isin(has_base)].drop_duplicates("unit")
        g = u.groupby(["cohort", "D"]).size().unstack(fill_value=0).reindex(columns=[1, 0], fill_value=0)
        rows.append(g.rename(columns={1: "treated", 0: "controls"}).assign(k=k).reset_index())
    return pd.concat(rows).pivot(index="cohort", columns="k", values=["treated", "controls"])


def cohort_balance(ld: pd.DataFrame, m_hat: np.ndarray, trim: float = 0.01) -> pd.DataFrame:
    """Cohort shares: treated, raw controls, and controls reweighted by m/(1-m) as in the ATT."""
    D = ld.D.to_numpy(int)
    m = np.clip(m_hat, trim, 1 - trim)
    w = pd.Series(np.where(D == 0, m / (1 - m), 0.0), index=ld.index)
    return pd.DataFrame({"treated": ld[D == 1].cohort.value_counts(normalize=True),
                         "controls_raw": ld[D == 0].cohort.value_counts(normalize=True),
                         "controls_weighted": w.groupby(ld.cohort).sum() / w.sum()}).fillna(0).sort_index()


# ---------------------------------------------------------------- dose response
# Doses are 0 for controls. dT: post-minus-pre mean of T = share x combined apportioned tax rate (pp).
# dose_e1: base-year dose = share_Se (base year e-1) x adoption-year rate T0/A0 (pp); provisional until the
# anticipation test on yearly 10-K shares decides between the e-1 and e-5 share.
RF_PAIR = "m=rf,l=rf"
CI90 = 1.645


def add_dose(ld: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Adds rate_e (adoption-year rate T/A at k = 0) and dose_e1 = share_Se x rate_e; controls get 0.

    share_Se is the footprint share averaged over the five pre-event years and frozen; with several adopting
    states, rate_e is their share-weighted rate. The name dose_e1 is historical (not a share at e-1); it is
    kept because the CSVs and the draft's number emitter read it.
    """
    r0 = panel[(panel.D == 1) & (panel.rel_time == 0)].drop_duplicates("unit").set_index("unit")
    rate = (r0["T"] / r0["A"]).rename("rate_e")
    out = ld.drop(columns=[c for c in ("rate_e", "dose_e1") if c in ld]).merge(
        rate, left_on="unit", right_index=True, how="left")
    out["dose_e1"] = np.where(out.D == 1, out.share_Se * out.rate_e, 0.0)
    return out


def dose_summary(ld: pd.DataFrame, doses=("dT", "dose_e1", "dA", "share_Se")) -> pd.DataFrame:
    t = ld[ld.D == 1]
    rows = {d: {"n": int(t[d].notna().sum()), "mean": t[d].mean(), "sd": t[d].std(),
                "p10": t[d].quantile(.1), "p50": t[d].median(), "p90": t[d].quantile(.9),
                "min": t[d].min(), "max": t[d].max()} for d in doses}
    return pd.DataFrame(rows).T


def plr_multi(ld: pd.DataFrame, treats: list[str], learner: str = "auto", x_cols=None, y: str = "dY",
              n_folds: int = 5, n_rep: int = 10, seed: int = 0, return_reps: bool = False) -> dict:
    """Partially linear model with J treatments: Y = T'theta + g(X) + e, cross-fitted as dml_cr.plr.

    With one treatment it reproduces dml_cr.plr exactly (same folds, learners and auto rule; the rule
    sums the relative out-of-fold MSEs of Y and of every treatment). phi is the n x J influence function,
    scaled so that dml_cr.cluster_se(phi[:, j], firm) is the SE of theta_j.
    """
    X = dc.design_matrix(ld, x_cols or XC)
    Y = ld[y].to_numpy(float)
    T = ld[treats].to_numpy(float)
    G = ld["firm"].to_numpy()
    n, J = T.shape
    rng = np.random.default_rng(seed)
    kinds = dc.PLR_CANDIDATES if learner == "auto" else (learner,)
    reps = []
    for r in range(n_rep):
        folds = dc.group_folds(G, n_folds, rng)
        preds = {}
        for k in kinds:
            reg = dc.make_learners(k, seed + r)[0]
            lh, mh = np.zeros(n), np.zeros((n, J))
            for f in range(n_folds):
                tr, te = folds != f, folds == f
                lh[te] = dc.clone(reg).fit(X[tr], Y[tr]).predict(X[te])
                for j in range(J):
                    mh[te, j] = dc.clone(reg).fit(X[tr], T[tr, j]).predict(X[te])
            preds[k] = (lh, mh)
        k = min(kinds, key=lambda k: np.mean((Y - preds[k][0]) ** 2) / np.var(Y)
                + sum(np.mean((T[:, j] - preds[k][1][:, j]) ** 2) / np.var(T[:, j]) for j in range(J)))
        u, V = Y - preds[k][0], T - preds[k][1]
        if J == 1:                                   # dml_cr.plr's arithmetic, bit for bit
            v = V[:, 0]
            th = np.array([np.sum(u * v) / np.sum(v * v)])
            phi = ((u - th[0] * v) * v / np.mean(v * v))[:, None]
        else:
            A = V.T @ V
            th = np.linalg.solve(A, V.T @ u)
            phi = (V * (u - V @ th)[:, None]) @ np.linalg.inv(A / n)
        se = np.array([dc.cluster_se(phi[:, j], G) for j in range(J)])
        reps.append({"theta": th, "se": se, "phi": phi, "kind": k,
                     "r2_l": 1 - np.mean(u ** 2) / np.var(Y)})
    agg = [dc._median_aggregate([rp["theta"][j] for rp in reps], [rp["se"][j] for rp in reps]) for j in range(J)]
    out = {"theta": dict(zip(treats, [a[0] for a in agg])), "se": dict(zip(treats, [a[1] for a in agg])),
           "n_units": n, "n_treated": int(ld.D.sum()) if "D" in ld else np.nan,
           "learners": pd.Series([rp["kind"] for rp in reps]).mode().iloc[0],
           "r2_l": float(np.median([rp["r2_l"] for rp in reps]))}
    if return_reps:
        out["reps"] = reps
    return out


def two_treatment(ld: pd.DataFrame, dose: str, learner: str = "auto", transform=None, **kw) -> dict:
    """dY = alpha*D + beta*D*(dose - mu1) + g(X) + e on units with the dose observed.
    transform: None, "winsor95" (cap at the treated p95) or "log"."""
    s = ld[ld[dose].notna()].reset_index(drop=True).copy()
    t = s.D == 1
    x = s[dose].astype(float)
    if transform == "winsor95":
        x = x.clip(upper=x[t].quantile(.95))
    elif transform == "log":
        x = np.log(x.where(t, np.nan))
    mu1 = x[t].mean()
    s["C"] = np.where(t, x - mu1, 0.0)
    r = plr_multi(s, ["D", "C"], learner=learner, **kw)
    return {"dose": dose, "transform": transform or "linear", "learner": learner, "mu1": mu1,
            "sd_dose_treated": x[t].std(), "alpha": r["theta"]["D"], "se_alpha": r["se"]["D"],
            "beta": r["theta"]["C"], "se_beta": r["se"]["C"], "mde_beta": 2.8 * r["se"]["C"],
            "n_units": r["n_units"], "n_treated": int(t.sum()), "chosen": r["learners"], "_reps": r.get("reps")}


def dose_bins(ld: pd.DataFrame, dose: str, within: bool = True, min_per_bin: int = 3):
    """Tercile (0, 1, 2) of `dose` among treated; within cohort if `within`. Cohorts with fewer than
    3 x min_per_bin treated are pooled into one group before cutting. Controls get NaN."""
    t = (ld.D == 1) & ld[dose].notna()
    if within:
        nt = ld[t].groupby("cohort").size()
        small = nt[nt < 3 * min_per_bin].index
        group = ld.cohort.astype(int).astype(str).where(~ld.cohort.isin(small), "pooled")
    else:
        group = pd.Series("all", index=ld.index)
    b = pd.Series(np.nan, index=ld.index)
    for _, idx in ld[t].groupby(group[t]).groups.items():
        rank = ld.loc[idx, dose].rank(method="first")
        b.loc[idx] = pd.qcut(rank, 3, labels=False).astype(float)
    return b, group.where(t)


def _att_reps(ld: pd.DataFrame, learner: str, n_folds: int, n_rep: int, seed: int) -> list[dict]:
    """One dr_did_att repetition per seed + r, keeping theta, SE, phi and m_hat of each."""
    out = []
    for r in range(n_rep):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = dc.dr_did_att(ld, XC, learner=learner, n_folds=n_folds, n_rep=1, seed=seed + r, return_phi=True)
        out.append({"theta": a["theta"], "se": a["se"], "phi": a["phi"], "m_hat": a["m_hat"]})
    return out


def bin_att(ld: pd.DataFrame, dose: str, within: bool = True, learner: str = RF_PAIR, label: str = "",
            n_folds: int = 5, n_rep: int = 10, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """ATT of each dose tercile against all controls, and the top-minus-bottom gap G (median over
    repetitions of the per-repetition gap and its firm-clustered SE, phi embedded as in subgroup_diff)."""
    base = ld[(ld.D == 0) | ld[dose].notna()].reset_index(drop=True)
    b, group = dose_bins(base, dose, within)
    base = base.assign(bin=b, bin_group=group)
    G = base.firm.to_numpy()
    rows, reps = [], {}
    for k in (0, 1, 2):
        keep = ((base.D == 0) | (base.bin == k)).to_numpy()
        sub = base[keep].reset_index(drop=True)
        reps[k] = _att_reps(sub, learner, n_folds, n_rep, seed)
        th, se = dc._median_aggregate([x["theta"] for x in reps[k]], [x["se"] for x in reps[k]])
        m_bar = np.mean([x["m_hat"] for x in reps[k]], axis=0)
        D = sub.D.to_numpy(int)
        mix = sub[D == 1].cohort.value_counts().sort_index()
        rows.append({"rows": label, "bin": k, "theta": th, "se": se, "n_treated": int(D.sum()),
                     "mean_dose": sub.loc[D == 1, dose].mean(),
                     "clipped_share": float(np.mean((m_bar < .01) | (m_bar > .99))),
                     "clipped_share_controls": float(np.mean((m_bar[D == 0] < .01) | (m_bar[D == 0] > .99))),
                     "ess_controls": ess_controls(m_bar, D),
                     "cohort_mix": "; ".join(f"{c}:{v}" for c, v in mix.items()),
                     "pooled_cohorts": ", ".join(sorted(set(base.loc[base.bin_group == "pooled", "cohort"].astype(int).astype(str)))),
                     "_keep": keep, "_m_bar": m_bar})
    gaps, ses = [], []
    for r in range(n_rep):
        full = {}
        for k in (0, 2):
            keep = rows[k]["_keep"]
            f = np.zeros(len(base))
            f[np.flatnonzero(keep)] = reps[k][r]["phi"] * len(base) / keep.sum()
            full[k] = f
        gaps.append(reps[2][r]["theta"] - reps[0][r]["theta"])
        ses.append(dc.cluster_se(full[2] - full[0], G))
    g, se_g = dc._median_aggregate(gaps, ses)
    out = pd.DataFrame(rows)
    out["flag_ess_lt_20"] = out.ess_controls < 20
    out["flag_treated_lt_40"] = out.n_treated < 40
    gap = {"rows": label, "dose": dose, "within": within, "G": g, "se_G": se_g, "t_G": g / se_g,
           "ci90_lo": g - CI90 * se_g, "ci90_hi": g + CI90 * se_g, "mde": 2.8 * se_g,
           "dose_gap": rows[2]["mean_dose"] - rows[0]["mean_dose"],
           "mean_dose_treated": base.loc[base.D == 1, dose].mean(), "n_units": len(base)}
    return out, gap, base


def weight_mass(base: pd.DataFrame, m_hat: np.ndarray) -> pd.DataFrame:
    """Among treated: share of units (the ATT's weight) vs share of m(1-m) (the PLR-on-D weight),
    by cohort and by dose bin. m_hat: repetition-averaged propensity on `base`."""
    t = (base.D == 1).to_numpy()
    w = pd.Series(m_hat * (1 - m_hat), index=base.index)[t]
    tb = base[t]
    out = []
    for by in ("cohort", "bin"):
        g = pd.DataFrame({"att_share": tb.groupby(by).size() / t.sum(),
                          "plr_share": w.groupby(tb[by]).sum() / w.sum()})
        out.append(g.rename_axis("level").reset_index().assign(by=by))
    return pd.concat(out)[["by", "level", "att_share", "plr_share"]]


def implied_att(ld: pd.DataFrame, learner_plr: str, n_folds: int = 5, n_rep: int = 10, seed: int = 0) -> dict:
    """ATT (RF pair) minus the PLR-implied ATT mu1 * theta_PLR(dT), with a firm-clustered SE from the
    combined influence function (ATT phi - mu1 * PLR phi - theta_PLR * IF of mu1), median over reps."""
    s = ld.reset_index(drop=True)
    D = s.D.to_numpy(int)
    G = s.firm.to_numpy()
    p = D.mean()
    mu1 = s.loc[D == 1, "dT"].mean()
    if_mu = D * (s.dT.to_numpy() - mu1) / p
    att = _att_reps(s, RF_PAIR, n_folds, n_rep, seed)
    plr_r = plr_multi(s, ["dT"], learner=learner_plr, n_folds=n_folds, n_rep=n_rep, seed=seed, return_reps=True)["reps"]
    d, se = [], []
    for a, q in zip(att, plr_r):
        th = q["theta"][0]
        d.append(a["theta"] - mu1 * th)
        se.append(dc.cluster_se(a["phi"] - mu1 * q["phi"][:, 0] - th * if_mu, G))
    diff, se_d = dc._median_aggregate(d, se)
    th_att, se_att = dc._median_aggregate([a["theta"] for a in att], [a["se"] for a in att])
    th_plr, se_plr = dc._median_aggregate([q["theta"][0] for q in plr_r], [q["se"][0] for q in plr_r])
    return {"learner_plr": learner_plr, "att_rf": th_att, "se_att": se_att, "theta_plr_dT": th_plr,
            "se_plr": se_plr, "mu1": mu1, "implied_att": mu1 * th_plr, "diff": diff, "se_diff": se_d,
            "t_diff": diff / se_d}


def lambda_ols(ld: pd.DataFrame, dose: str = "dT") -> float:
    """lambda = Cov(D~, T~) / Var(T~), ~ = residual on the design matrix (OLS); links theta_PLR to alpha, beta."""
    X = np.column_stack([np.ones(len(ld)), dc.design_matrix(ld, XC)])
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    Dt, Tt = res(ld.D.to_numpy(float)), res(ld[dose].to_numpy(float))
    return float(Dt @ Tt / (Tt @ Tt))


def metric_diff(ld: pd.DataFrame, dose_a: str = "dA", dose_b: str = "dose_e1", learner: str = "auto",
                n_folds: int = 5, n_rep: int = 10, seed: int = 0) -> dict:
    """Per-SD within-treated slopes on two doses (separate two-treatment models, same folds and sample)
    and the firm-clustered SE of their difference."""
    s = ld[ld[dose_a].notna() & ld[dose_b].notna()].reset_index(drop=True)
    G = s.firm.to_numpy()
    fits = {d: two_treatment(s, d, learner, n_folds=n_folds, n_rep=n_rep, seed=seed, return_reps=True)
            for d in (dose_a, dose_b)}
    sd = {d: fits[d]["sd_dose_treated"] for d in fits}
    diffs, ses = [], []
    for ra, rb in zip(fits[dose_a]["_reps"], fits[dose_b]["_reps"]):
        diffs.append(ra["theta"][1] * sd[dose_a] - rb["theta"][1] * sd[dose_b])
        ses.append(dc.cluster_se(ra["phi"][:, 1] * sd[dose_a] - rb["phi"][:, 1] * sd[dose_b], G))
    d, se = dc._median_aggregate(diffs, ses)
    return {"learner": learner, f"beta_sd_{dose_a}": fits[dose_a]["beta"] * sd[dose_a],
            f"se_sd_{dose_a}": fits[dose_a]["se_beta"] * sd[dose_a],
            f"beta_sd_{dose_b}": fits[dose_b]["beta"] * sd[dose_b],
            f"se_sd_{dose_b}": fits[dose_b]["se_beta"] * sd[dose_b],
            "diff": d, "se_diff": se, "t_diff": d / se, "n_units": len(s)}


def rate_check(ld: pd.DataFrame, min_treated: int = 5, **kw) -> tuple[pd.DataFrame, dict]:
    """Cohort ATT (cohort's treated vs all controls, RF pair) on the cohort's adoption-year rate, WLS with
    n-treated weights; descriptive (few cohorts, conventional WLS SE)."""
    rows = []
    for c, g in ld[ld.D == 1].groupby("cohort"):
        if len(g) < min_treated:
            continue
        sub = ld[(ld.D == 0) | (ld.cohort == c) & (ld.D == 1)]
        r = fit_one(sub, RF_PAIR, with_plr=False, **kw)
        rows.append({"cohort": c, "theta": r["theta"], "se": r["se"], "n_treated": len(g),
                     "rate": g.rate_e.mean()})
    t = pd.DataFrame(rows)
    w = t.n_treated.to_numpy(float)
    Z = np.column_stack([np.ones(len(t)), t.rate.to_numpy()])
    W = np.diag(w)
    b = np.linalg.solve(Z.T @ W @ Z, Z.T @ W @ t.theta.to_numpy())
    e = t.theta.to_numpy() - Z @ b
    s2 = (w * e ** 2).sum() / (len(t) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Z.T @ W @ Z)))
    return t, {"slope": b[1], "se_slope": se[1], "t_slope": b[1] / se[1], "n_cohorts": len(t)}


def residual_by_dose(ld: pd.DataFrame, dose: str = "dose_e1", n_bins: int = 10, seed: int = 0) -> pd.DataFrame:
    """Treated units: mean of dY - l0_hat(X) (cross-fitted RF, controls-only outcome model, one repetition)
    by equal-count dose bin; aggregates only."""
    s = ld[ld[dose].notna()].reset_index(drop=True)
    X, Y, D = dc.design_matrix(s, XC), s.dY.to_numpy(float), s.D.to_numpy(int)
    folds = dc.group_folds(s.firm.to_numpy(), 5, np.random.default_rng(seed))
    _, l_hat = dc._oof(X, Y, D, folds, "rf", seed, 5)
    t = s[D == 1].assign(res=(Y - l_hat)[D == 1])
    t["q"] = pd.qcut(t[dose].rank(method="first"), n_bins, labels=False)
    g = t.groupby("q").agg(dose_mean=(dose, "mean"), res_mean=("res", "mean"), res_sd=("res", "std"), n=("res", "size"))
    g["res_se"] = g.res_sd / np.sqrt(g.n)
    return g.drop(columns="res_sd")


def margin_reading(G: float, se: float, B: float) -> str:
    """Pre-stated rule, table order breaks ties."""
    t = G / se
    lo, hi = G - CI90 * se, G + CI90 * se
    if t >= 1.96:
        return "Increasing"
    if t <= -1.96:
        return "Decreasing (heterogeneity; flag selection)"
    if lo <= 0 <= hi and not (lo <= B <= hi):
        return "Consistent with extensive (proportional rejected, flat not rejected)"
    return f"Inconclusive (MDE {2.8 * se:.3f})"


def dose_response(panel: pd.DataFrame, out_dir: Path, n_folds: int = 5, n_rep: int = 10, seed: int = 0) -> pd.DataFrame:
    """All dose-response checks on the headline sample; one CSV per check in out_dir; returns the 5-row summary."""
    kw = dict(n_folds=n_folds, n_rep=n_rep, seed=seed)
    ld = add_dose(unit_table(sample(panel, "headline")), panel)
    ds = ld[ld.dose_e1.notna()].reset_index(drop=True)
    dose_summary(ld).to_csv(out_dir / "dose_summary.csv")

    # check 1: ATT vs PLR-implied ATT
    imp = pd.DataFrame([implied_att(ld, k, **kw) for k in ("auto", RF_PAIR)])
    imp["lambda_ols"] = lambda_ols(ld, "dT")
    imp.to_csv(out_dir / "dose_implied.csv", index=False)

    # primary estimand: two-treatment PLR (level alpha, slope beta)
    tt = [two_treatment(ds, "dose_e1", k, **kw) for k in ("auto", RF_PAIR)]
    tt += [two_treatment(ds, "dose_e1", "auto", tr, **kw) for tr in ("winsor95", "log")]
    tt += [two_treatment(ld, "dT", k, **kw) for k in ("auto", RF_PAIR)]
    two = pd.DataFrame([{k: v for k, v in r.items() if k != "_reps"} for r in tt])
    two["implied_plr_slope_extensive"] = two.alpha * imp.lambda_ols.iloc[0]    # lambda*alpha benchmark
    two.to_csv(out_dir / "dose_twotreat.csv", index=False)

    # check 2: dose bins (primary within-cohort on dose_e1) + rows
    tex = ds.cohort == 2006
    specs = [("within_e1", ds, "dose_e1", True), ("pooled_e1", ds, "dose_e1", False),
             ("texas_e1", ds[tex | (ds.D == 0)], "dose_e1", True), ("ex_texas_e1", ds[~tex | (ds.D == 0)], "dose_e1", True),
             ("within_dT", ld, "dT", True), ("pooled_dT", ld, "dT", False),
             ("pooled_share", ld, "share_Se", False)]
    bins, gaps, bases, prim_base, prim_bins = [], [], [], None, None
    for label, d, dose, within in specs:
        b, g, base = bin_att(d.reset_index(drop=True), dose, within, label=label, **kw)
        bins.append(b)
        gaps.append(g)
        bases.append(base)
        if label == "within_e1":
            prim_base, prim_bins = base, b
    pl = unit_table(sample(panel, "headline"), k=-2, base_k=-1)            # pre-period placebo
    pl = pl.merge(ds[["unit", "dose_e1"]], on="unit", how="inner")
    b, g, base = bin_att(pl, "dose_e1", True, label="placebo_k-2_within_e1", **kw)
    bins.append(b)
    gaps.append(g)
    bases.append(base)
    bins = pd.concat(bins)
    bins.drop(columns=["_keep", "_m_bar"]).to_csv(out_dir / "dose_bins.csv", index=False)

    # benchmark B per row, from the ATT on that row's own base sample (one fit per distinct sample)
    att_cache = {}

    def att_on(d: pd.DataFrame) -> dict:
        key = tuple(sorted(d.unit))
        if key not in att_cache:
            att_cache[key] = fit_one(d.reset_index(drop=True), RF_PAIR, with_plr=False, **kw)
        return att_cache[key]

    att_s = att_on(ds)
    gaps = pd.DataFrame(gaps)
    placebo = gaps.rows.str.startswith("placebo")
    gaps["theta_same_sample"] = [np.nan if pb else att_on(bs)["theta"] for pb, bs in zip(placebo, bases)]
    gaps["B"] = gaps.theta_same_sample * gaps.dose_gap / gaps.mean_dose_treated
    gaps["reading"] = ["n/a (placebo; tests G = 0)" if pb else margin_reading(r.G, r.se_G, r.B)
                       for pb, r in zip(placebo, gaps.itertuples())]
    gaps.to_csv(out_dir / "dose_bins_gap.csv", index=False)

    # check 4: estimator bridge 2x2 and weight mass
    bridge = [{"estimator": "DR-DiD", "treatment": "D", "learner": RF_PAIR, "estimate": att_s["theta"], "se": att_s["se"]}]
    for k in ("auto", RF_PAIR):
        for tr in ("D", "dose_e1"):
            r = plr_multi(ds, [tr], learner=k, **kw)
            bridge.append({"estimator": "PLR", "treatment": tr, "learner": k, "estimate": r["theta"][tr], "se": r["se"][tr]})
    gp = gaps.set_index("rows").loc["within_e1"]
    bridge.append({"estimator": "DR-DiD bins", "treatment": "dose_e1 (G / dose gap, per pp)", "learner": RF_PAIR,
                   "estimate": gp.G / gp.dose_gap, "se": gp.se_G / gp.dose_gap})
    for k in ("auto", RF_PAIR):                                              # original checks 3 and 5
        tr_only = plr_multi(ld[ld.D == 1].reset_index(drop=True), ["dT"], learner=k, **kw)
        bridge.append({"estimator": "PLR treated only", "treatment": "dT", "learner": k,
                       "estimate": tr_only["theta"]["dT"], "se": tr_only["se"]["dT"]})
        r = plr_multi(ld, ["dA"], learner=k, **kw)
        bridge.append({"estimator": "PLR", "treatment": "dA", "learner": k, "estimate": r["theta"]["dA"], "se": r["se"]["dA"]})
    bridge = pd.DataFrame(bridge)
    bridge["n_units"] = len(ds)
    bridge.to_csv(out_dir / "dose_bridge.csv", index=False)
    assert (prim_base.unit.to_numpy() == ds.unit.to_numpy()).all()
    weight_mass(prim_base, att_s["m_hat"]).to_csv(out_dir / "dose_weight_mass.csv", index=False)

    # check 5: metric, rate check
    met = pd.DataFrame([metric_diff(ds, "dA", "dose_e1", k, **kw) for k in ("auto", RF_PAIR)])
    met.to_csv(out_dir / "dose_metric.csv", index=False)
    rt, rs = rate_check(ds, **kw)
    rt.assign(**{f"wls_{k}": v for k, v in rs.items()}).to_csv(out_dir / "dose_rate.csv", index=False)

    # 5-row summary
    a_auto = two.query("dose == 'dose_e1' and learner == 'auto' and transform == 'linear'").iloc[0]
    a_rf = two.query("dose == 'dose_e1' and learner == @RF_PAIR and transform == 'linear'").iloc[0]
    plr_d = bridge.query("estimator == 'PLR' and treatment == 'D' and learner == 'auto'").iloc[0]
    i_auto = imp.set_index("learner_plr").loc["auto"]
    m_auto = met.set_index("learner").loc["auto"]
    beta_t = a_auto.beta / a_auto.se_beta
    summary = pd.DataFrame([
        {"check": "1 ATT vs PLR-implied ATT (mu1 x theta_PLR on dT)", "estimate": i_auto["diff"], "se": i_auto.se_diff,
         "reading": "gap significant" if abs(i_auto.t_diff) >= 1.96 else "gap within sampling error"},
        {"check": "2 Dose bins: within-cohort top-minus-bottom gap G (dose_e1)", "estimate": gp.G, "se": gp.se_G,
         "reading": gp.reading},
        {"check": "3 Within-treated slope beta (two-treatment PLR, dose_e1, per pp)", "estimate": a_auto.beta,
         "se": a_auto.se_beta,
         "reading": ("> 0" if beta_t >= 1.96 else "< 0" if beta_t <= -1.96 else "not distinguishable from 0")
                    + ("; RF agrees in sign" if np.sign(a_rf.beta) == np.sign(a_auto.beta) else "; RF sign differs")},
        {"check": "4 Weighting: PLR on D minus same-sample DR-DiD ATT", "estimate": plr_d.estimate - att_s["theta"],
         "se": att_s["se"], "reading": "weighting: yes" if abs(plr_d.estimate - att_s["theta"]) > att_s["se"] else "weighting: no"},
        {"check": "5 Metric: per-SD slope on dA minus on dose_e1", "estimate": m_auto["diff"], "se": m_auto.se_diff,
         "reading": "metric: yes" if abs(m_auto.t_diff) >= 1.96 else "metric: no"},
    ])
    summary.to_csv(out_dir / "dose_summary_table.csv", index=False)
    return summary
