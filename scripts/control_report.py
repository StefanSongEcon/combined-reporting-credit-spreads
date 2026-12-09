"""Compares the control sets and the sample rules, and writes the aggregate tables.

Question  Which changes of the control set or the sample move the estimated effect on spreads by more than estimation noise?
Reads     data/derived/controls/*.npz (scripts/control_sets.py), results/dml/readme_numbers.csv
Writes    results/controls/control_sets.csv, placebo.csv, control_sets.png, README.md   aggregates only
Run       python scripts/control_report.py   (seconds)

Paired difference of a row: its estimate minus the current set's. Variance = median over repetitions of
[firm-clustered variance of the difference of the influence functions + (that repetition's difference - reported
difference)^2] + tau^2. tau^2 is the mean squared placebo difference (larger of the two placebo sizes), a margin for
estimation noise. The placebo draws show that the first term alone is already large enough, so the intervals are wide.

Reading, written before the drop-one comparisons were computed; no reading changes the control set, which comes from the graph:
    differs                     95% interval excludes zero and the change is at least 0.045 log points
                                (half the standard error of the pooled effect)
    detectable but small        95% interval excludes zero, change below 0.045
    no detectable difference    otherwise; the interval shows what cannot be ruled out
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import control_sets as cs  # noqa: E402

OUT = cs.REPO / "results" / "controls"
MARGIN, Z, MAX_PLACEBO_REJECT = 0.045, 1.959964, 2
POOLED = ["k2", "k3", "k4"]
TARGET_FITS = {"pooled": POOLED, "average": ["avg"]}
LABEL = {"current": "Current controls", "drop_accounting": "Without accounting ratios",
         "drop_market": "Without market-based ratios", "drop_maturity": "Without bond maturity",
         "drop_liquidity": "Without bond liquidity", "drop_state_economy": "Without state economy",
         "drop_state_tax": "Without state tax rate",
         "drop_optional": "Without pre-1990 exposure and number of states", "drop_industry": "Without industry",
         "none": "No controls (cohort only)", "plus_pre_spread": "With pre-period spread (sensitivity only)",
         "later_cohort": "Without firms treated in a later cohort",
         "later_none": "Treated firms with no observed later footprint",
         "later_by_year": "Treated firms with no later adoption by that year",
         "later_5pct": "Treated firms with at most 5% later footprint"}
MISSING = {"plus_rating": "With credit rating before the window",
           "plus_other_tax": "With tax changes in other footprint states"}
COLUMNS = ["row", "label", "n_units",
           *(f"{t}_{c}" for t in TARGET_FITS for c in ("effect", "se", "diff", "diff_se", "diff_lo95", "diff_hi95", "reading")),
           "auc_treatment", "r2_outcome", "effective_controls"]


def load(row: str, target: str) -> list[dict]:
    out = []
    for t in TARGET_FITS.get(target, [target]):
        with np.load(cs.CACHE / f"{row}__{t}.npz") as z:
            r = {k: (z[k] if z[k].ndim else z[k].item()) for k in z.files}
        assert r["stamp"] == cs.stamp(), f"{row}__{t}: fitted with other data or code; rerun control_sets.py"
        out.append(r)
    return out


def point(fits: list[dict]) -> float:
    return float(np.mean([f["theta"] for f in fits]))


def firm_sums(fits: list[dict]) -> pd.DataFrame:
    """Firm x repetition: influence of each firm on the mean of the fits' estimates."""
    parts = [pd.DataFrame(f["phi"] / len(f["phi"])).groupby(f["firm"]).sum() for f in fits]
    return sum((p.reindex(sorted(set().union(*(q.index for q in parts))), fill_value=0.0) for p in parts)) / len(parts)


def level_se(fits: list[dict]) -> float:
    """SE of the mean of the estimates: reported SEs, with the correlation of the influence functions averaged over
    the two middle repetitions of each estimate."""
    D, C = np.array([f["se"] for f in fits]), 0.0
    firms = sorted(set().union(*(f["firm"] for f in fits)))
    for side in (0, 1):
        F = []
        for f in fits:
            n = len(f["thetas"])
            rep = np.argsort(f["thetas"], kind="stable")[[(n - 1) // 2, n // 2][side]]
            F.append(pd.Series(f["phi"][:, rep]).groupby(f["firm"]).sum().reindex(firms, fill_value=0.0) / len(f["phi"]))
        F = np.column_stack(F)
        C = C + F.T @ F / 2
    sd = np.sqrt(np.diag(C))
    return float(np.sqrt(np.sum(C / np.outer(sd, sd) * np.outer(D, D))) / len(fits))


def paired(row: list[dict], base: list[dict], tau2: float = 0.0) -> dict:
    d = point(row) - point(base)
    d_r = np.mean([f["thetas"] for f in row], axis=0) - np.mean([f["thetas"] for f in base], axis=0)
    a, b = firm_sums(row), firm_sums(base)
    idx = a.index.union(b.index)
    F = a.reindex(idx, fill_value=0.0) - b.reindex(idx, fill_value=0.0)
    return {"diff": d, "se": float(np.sqrt(np.median((F ** 2).sum().to_numpy() + (d_r - d) ** 2) + tau2))}


def reading(diff: float, se: float) -> str:
    if abs(diff) <= Z * se:
        return "no detectable difference"
    return "differs" if abs(diff) >= MARGIN else "detectable but small"


def placebo(target: str) -> tuple[float, list[dict]]:
    base, rows, tau2 = load("current", target), [], {}
    for group in ("liquidity", "accounting"):
        r = [paired(base, load(p, target)) for p in cs.PLACEBOS if p.split("_")[1] == group]
        d, se = np.array([x["diff"] for x in r]), np.array([x["se"] for x in r])
        tau2[group] = float(np.mean(d ** 2))
        loo = (np.sum(d ** 2) - d ** 2) / (len(d) - 1)          # noise from the other draws only
        rows.append({"target": target, "placebo_columns": len(cs.GROUPS[group]), "draws": len(d), "mean_diff": d.mean(),
                     "noise_sd": np.sqrt(tau2[group]), "mean_paired_se": se.mean(),
                     "rejections_without_noise_term": int(np.sum(np.abs(d) > Z * se)),
                     "rejections_with_noise_term": int(np.sum(np.abs(d) > Z * np.sqrt(se ** 2 + loo)))})
    return max(tau2.values()), rows


def later_counts() -> dict:
    """Treated units kept by the later-adoption rule. No cohort total of the clean sample is given: subtracting it from
    results/cohort_counts.csv would reveal cells that results/stack_contamination.md suppresses."""
    st = cs.da.sample(cs.da.load_panel(), "headline")
    f = cs.later_footprint(st)
    u = st[st.D == 1].groupby("unit").agg(cohort=("cohort", "first"), last=("year", "max"))
    cohorts = sorted(st.cohort.unique())
    end = u.cohort.map(lambda c: max([x for x in cohorts if c < x <= c + cs.WINDOW_POST], default=c))
    keep = f[u.index] <= 1e-9
    out = {"treated": len(u), "kept": int(keep.sum()),
           "kept_2006": int((keep & (u.cohort == 2006)).sum()), "kept_5pct": int((f[u.index] <= 0.05 + 1e-9).sum()),
           "unchecked": int((keep & (u["last"] < end)).sum())}
    tr = st[st.D == 1]
    reached = (tr.A - tr.share_Se > 1e-9).groupby(tr.rel_time).mean()
    out |= {f"reached{k}": round(100 * reached[k]) for k in (1, 2, 3, 4)}
    span = st[st.rel_time == cs.WINDOW_POST].unit
    out |= {"stay_kept": round(100 * keep.index[keep].isin(span).mean()), "stay_dropped": round(100 * keep.index[~keep].isin(span).mean()),
            "stay_controls": round(100 * pd.Index(st.unit[st.D == 0].unique()).isin(span).mean())}
    assert min(out.values()) >= 5 and out["kept"] - out["kept_2006"] >= 5 and out["kept"] - out["unchecked"] >= 5
    return out


def gates() -> None:
    """The current set must reproduce the published estimates. Other BLAS or scikit-learn builds can move forests by
    more than the tolerance; environment.lock.yml gives the versions used."""
    hint = "does not reproduce results/dml/readme_numbers.csv (or other library versions: see environment.lock.yml)"
    ref = pd.read_csv(cs.REPO / "results" / "dml" / "readme_numbers.csv").set_index("name").value
    pairs = [(f, f"att_{f}") for f in POOLED]
    for t, name in pairs:
        r = load("current", t)[0]
        assert np.allclose([r["theta"], r["se"]], [ref[name], ref[f"{name}_se"]], rtol=0, atol=1e-5), f"{name} {hint}"
    r = load("current", "avg")[0]
    assert np.allclose([r["se"], r["ess_controls"], r["r2_l0"], 100 * r["share_at_bounds"]],
                       ref[["se_rf", "ess_rf", "r2_l0_rf", "clipped_rf_pct"]], rtol=0, atol=1e-5), f"se_rf {hint}"
    for row, name in (("current", "att_auto"), ("plus_pre_spread", "crdml")):
        r = load(row, "avg_auto")[0]
        assert np.allclose([r["theta"], r["se"]], [ref[name], ref[f"{name}_se"]], rtol=0, atol=1e-5), f"{name} {hint}"
    for t in [*POOLED, "avg"]:
        base = load("current", t)[0]
        for row in [r for r in cs.ROWS if r not in cs.SAMPLE_ROWS] + cs.PLACEBOS:
            assert np.array_equal(load(row, t)[0]["unit"], base["unit"]), f"{row} {t}: units differ"


def table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, plc = {r: {"row": r, "label": LABEL[r]} for r in cs.ROWS}, []
    for target in TARGET_FITS:
        tau2, p = placebo(target)
        plc += p
        usable = sum(x["rejections_with_noise_term"] for x in p) <= MAX_PLACEBO_REJECT
        base = load("current", target)
        for r in [r for r in cs.ROWS if set(TARGET_FITS[target]) <= set(cs.row_targets(r))]:
            fits = load(r, target)
            rows[r].update({f"{target}_effect": point(fits), f"{target}_se": level_se(fits)})
            if r != "current":
                d = paired(fits, base, tau2)
                rows[r].update({f"{target}_diff": d["diff"], f"{target}_diff_se": d["se"],
                                f"{target}_diff_lo95": d["diff"] - Z * d["se"], f"{target}_diff_hi95": d["diff"] + Z * d["se"],
                                f"{target}_reading": reading(d["diff"], d["se"]) if usable else "not read: placebo check failed"})
    for r in [r for r in cs.ROWS if "avg" in cs.row_targets(r)]:
        f = load(r, "avg")[0]
        rows[r].update(n_units=len(f["unit"]), auc_treatment=round(f["auc_m"], 3), r2_outcome=round(f["r2_l0"], 3),
                       effective_controls=round(f["ess_controls"]))
    for r, lab in MISSING.items():
        rows[r] = {"row": r, "label": lab, "pooled_reading": "not estimable with the data in hand",
                   "average_reading": "not estimable with the data in hand"}
    t = pd.DataFrame(rows.values())[COLUMNS]
    t["n_units"], t["effective_controls"] = t.n_units.astype("Int64"), t.effective_controls.astype("Int64")
    return t, pd.DataFrame(plc)


def figure(t: pd.DataFrame) -> None:
    d = t[t.pooled_diff.notna()].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    ax.axvspan(-MARGIN, MARGIN, color="0.92", lw=0)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.errorbar(d.pooled_diff, range(len(d)), xerr=Z * d.pooled_diff_se, fmt="o", color="#1f4e79", ms=5, lw=1.4)
    ax.set_yticks(range(len(d)), d.label)
    ax.set_xlabel("Change in the pooled effect, years 2 to 4, against the current\nspecification (log points, 95% interval; band: changes below 0.045)")
    ax.xaxis.label.set_size(8)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "control_sets.png", metadata={"Software": None})
    plt.close(fig)


def readme(t: pd.DataFrame, p: pd.DataFrame) -> str:
    x = t.set_index("row")
    num = lambda v: f"{v:.3f}"  # noqa: E731
    lines = ["| Row | Effect, years 2 to 4 (SE) | Change (95% interval) | Reading |", "|---|---|---|---|"]
    for r, s in x.iterrows():
        eff = "" if pd.isna(s.pooled_effect) else f"{num(s.pooled_effect)} ({num(s.pooled_se)})"
        chg = "" if pd.isna(s.pooled_diff) else f"{s.pooled_diff:+.3f} [{num(s.pooled_diff_lo95)}, {num(s.pooled_diff_hi95)}]"
        lines.append(f"| {s.label} | {eff} | {chg} | {'' if pd.isna(s.pooled_reading) else s.pooled_reading} |")
    q = p[p.target == "pooled"]
    k = int(q.rejections_with_noise_term.sum())
    verdict = "so the readings stand" if k <= MAX_PLACEBO_REJECT else "so no row is read"
    both = lambda r, t="pooled": f"{num(x[f'{t}_effect'][r])} (SE {num(x[f'{t}_se'][r])})"  # noqa: E731
    ci = lambda r: "{:.2f} to {:.2f}".format(*(x.pooled_effect[r] + s * Z * x.pooled_se[r] for s in (-1, 1)))  # noqa: E731
    ref = pd.read_csv(cs.REPO / "results" / "dml" / "readme_numbers.csv").set_index("name").value
    c = later_counts()
    assert c["kept"] == c["treated"] - (x.n_units["current"] - x.n_units["later_none"])
    return f"""# Controls for the spread effect

Written by `scripts/control_graph.py` (`edges.csv`, `roles.csv`, `graph_check.md`) and `scripts/control_report.py` (the
other files). Aggregates only.

The controls come from the causal graph, not from these estimates. The graph keeps all 21 current controls and the
industry and cohort dummies. It adds two controls that are not in the data yet, the credit rating before the window and
tax changes in the firm's other footprint states, and it rules out the pre-period spread. No row below satisfies the
graph, because every row lacks the two missing controls.

Effects are in log points, on the clean-unit sample ({x.n_units['current']} units; fewer in the four sample rows). The effect for years 2 to 4 is the equal-weight mean of
the three yearly estimates, each over the units observed that year. Random forests fit both nuisance models in every row.

{chr(10).join(lines)}

How to read the table:

- **Differs** means that the 95% interval of the change excludes zero and the change is at least {MARGIN} log points, half the
  standard error of the pooled effect. **Detectable but small** means that the interval excludes zero and the change is
  below {MARGIN}. The rule was written before the drop-one comparisons were computed; the estimates for the current
  controls, with the pre-period spread and without firms treated in a later cohort were known by then. The three
  rows based on later footprint were added after the other rows had been read. Nothing is adjusted for the {int(x.pooled_diff.notna().sum())} comparisons.
- **No detectable difference** does not mean that a control is unnecessary; the interval shows what cannot be ruled out.
  Accounting, market-based, maturity and liquidity controls measure the same credit quality under the graph, so each can
  look idle while they matter together. Only the row without controls drops them jointly.
- **The pre-period spread** is a sensitivity check. A small change does not make it a valid control.
- **The later-adoption rule** removes {c['treated'] - c['kept']} of the {c['treated']} treated units. The graph requires zero footprint in states that adopt
  after the unit's own cohort, inside its window. Footprint is frozen before enactment. The sample already requires this
  of control units; the row with no observed later footprint requires it of treated units too. {c['kept']} remain, {c['kept_2006']} of them
  in the 2006 Texas cohort, and the effect for years 2 to 4 is {both('later_none')}, with a 95% interval from {ci('later_none')}.
  - With all treated units, the estimate is the effect of every adoption that has reached a treated firm by that year: its
    cohort's and the later ones. Later adoptions have reached {c['reached1']}%, {c['reached2']}%, {c['reached3']}% and {c['reached4']}% of the treated units observed in
    years 1, 2, 3 and 4, so the path by year is not the response to one adoption. Under the rule, the estimate is the
    effect of one cohort's adoption on firms with no footprint in the later states.
  - Either reading needs conditions of its own: with all treated units, later adoptions that firms do not anticipate and
    that are unrelated to their spread trends given the controls; under the rule, no spillover from later adoptions to
    firms without footprint there.
  - The two samples hold different firms, so the change does not measure what later adoptions add, and "no detectable
    difference" does not mean that the rule is harmless to skip.
  - {c['unchecked']} of the {c['kept']} remaining units leave the data before the last adoption in their window. A treated firm with later
    footprint stays only if it leaves first, and control firms are not selected this way: {c['stay_kept']}% of the remaining treated
    units have a spread in year 4, against {c['stay_dropped']}% of those removed and {c['stay_controls']}% of control units. The next row avoids this.
    For each year it keeps the treated units that no later adoption has reached by then, whether or not they leave
    afterwards, and gives {both('later_by_year')}. It assumes that later adoptions are not anticipated.
  - New Mexico's 2019 law falls inside the windows of the 2015 and 2018 cohorts. The paper excludes it, so neither group
    is screened on it.
  - Allowing up to 5% of footprint in later states keeps {c['kept_5pct']} treated units and gives {both('later_5pct')}.
  - The row without firms treated in a later cohort uses footprint measured after enactment as well, so it is a different
    rule. It misses most firms with later footprint, because a firm with footprint in an earlier adopter does not count as
    treated in a later cohort.
  - The headline keeps all treated units until the main sample is decided.
- **The optional controls** stay in, as stated before the comparisons were read: once the missing controls, the
  later-adoption rule and footprint frozen before enactment are in, keeping them is valid even if one of them affects
  spread changes directly, and dropping them is not. Without them the
  standard error falls from {num(x.pooled_se['current'])} to {num(x.pooled_se['drop_optional'])}, and
  the average effect goes from {both('current', 'average')} to {both('drop_optional', 'average')}. The fall in the standard error is not
  explained yet; the effective number of controls also falls, from {x.effective_controls['current']} to {x.effective_controls['drop_optional']}.
- **Placebo check.** Adding permuted, uninformative copies of controls moves the pooled effect by about {num(q.noise_sd.max())} log points
  (root mean square, larger of two sizes). The intervals include this noise as a margin. With it, {k} of {int(q.draws.sum())} placebo changes
  are called different from zero (limit {MAX_PLACEBO_REJECT}), {verdict}; without it, {int(q.rejections_without_noise_term.sum())} of {int(q.draws.sum())}. The check would catch
  intervals that are too narrow; for uninformative controls these are too wide.

`control_sets.csv` adds the average effect over years 0 to 4 and, for that sample, how well the controls predict treatment
(AUC) and the outcome among controls (out-of-fold R²), and the effective number of controls. Its average effects,
{num(x.average_effect['current'])} with the current controls and {num(x.average_effect['plus_pre_spread'])} with the pre-period spread, differ from {num(ref['att_auto'])} and {num(ref['crdml'])} in the
main README, because the main README lets the code choose the learner and this table fixes random forests.
"""


def main() -> None:
    gates()
    t, p = table()
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "control_sets.csv", index=False, float_format="%.6f", lineterminator="\n")
    p.to_csv(OUT / "placebo.csv", index=False, float_format="%.6f", lineterminator="\n")
    figure(t)
    (OUT / "README.md").write_text(readme(t, p), encoding="utf-8")
    print(t[["row", "pooled_effect", "pooled_se", "pooled_diff", "pooled_diff_se", "pooled_reading", "average_effect",
             "average_diff", "average_diff_se", "average_reading"]].round(3).to_string(index=False))
    print(p.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
