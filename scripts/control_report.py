"""Compares the twelve control sets and writes the aggregate tables.

Question  Which changes of the control set move the estimated effect on spreads by more than estimation noise?
Reads     data/derived/controls/*.npz (scripts/control_sets.py), results/dml/readme_numbers.csv
Writes    results/controls/control_sets.csv, placebo.csv, control_sets.png, README.md   aggregates only
Run       python scripts/control_report.py   (seconds)

Paired difference of a row: its estimate minus the current set's. Variance = median over repetitions of
[firm-clustered variance of the difference of the influence functions + (that repetition's difference - reported
difference)^2] + tau^2. tau^2 is the mean squared placebo difference (larger of the two placebo sizes): when a dropped
group is irrelevant the influence functions cancel, and only estimation noise, which they omit, is left.

Reading, fixed before the drop-one rows were run; no reading changes the control set, which comes from the graph:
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
         "later_rule": "Current controls, later-adoption rule"}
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
        for row in cs.ROWS[:-1] + cs.PLACEBOS:
            assert np.array_equal(load(row, t)[0]["unit"], base["unit"]), f"{row} {t}: units differ"


def table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, plc = {r: {"row": r, "label": LABEL[r]} for r in cs.ROWS}, []
    for target in TARGET_FITS:
        tau2, p = placebo(target)
        plc += p
        usable = sum(x["rejections_with_noise_term"] for x in p) <= MAX_PLACEBO_REJECT
        base = load("current", target)
        for r in cs.ROWS:
            fits = load(r, target)
            rows[r].update({f"{target}_effect": point(fits), f"{target}_se": level_se(fits)})
            if r != "current":
                d = paired(fits, base, tau2)
                rows[r].update({f"{target}_diff": d["diff"], f"{target}_diff_se": d["se"],
                                f"{target}_diff_lo95": d["diff"] - Z * d["se"], f"{target}_diff_hi95": d["diff"] + Z * d["se"],
                                f"{target}_reading": reading(d["diff"], d["se"]) if usable else "not read: placebo check failed"})
    for r in cs.ROWS:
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
    ax.set_xlabel("Change in the pooled effect, years 2 to 4, against the current\ncontrols (log points, 95% interval; band: changes below 0.045)")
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
    optional = "" if x.pooled_reading["drop_optional"] != "differs" else """
- **The optional controls.** Dropping pre-1990 exposure and the number of states moves the estimate. This speaks against
  the graph's verdict that they are optional: a direct effect of either on spread changes would make it required. Both
  are in the current set and stay there."""
    return f"""# Controls for the spread effect

Written by `scripts/control_graph.py` (`edges.csv`, `roles.csv`, `graph_check.md`) and `scripts/control_report.py` (the
other files). Aggregates only.

The controls come from the causal graph, not from these estimates. The graph keeps all 21 current controls and the
industry and cohort dummies. It adds two controls that are not in the data yet, the credit rating before the window and
tax changes in the firm's other footprint states, and it rules out the pre-period spread. No row below satisfies the
graph, because every row lacks the two missing controls.

Effects are in log points, on the clean-unit sample ({x.n_units['current']} units; {x.n_units['later_rule']} under the later-adoption rule). The effect for years 2 to 4 is the equal-weight mean of
the three yearly estimates, each over the units observed that year. Random forests fit both nuisance models in every row.

{chr(10).join(lines)}

How to read the table:

- **Differs** means that the 95% interval of the change excludes zero and the change is at least {MARGIN} log points, half the
  standard error of the pooled effect. The rule was fixed before the drop-one rows were run. It is not adjusted for
  the 11 comparisons. **Detectable but small** means that the interval excludes zero and the change is below {MARGIN}.
- **No detectable difference** does not mean that a control is unnecessary; the interval shows what cannot be ruled out.
  Accounting, market-based, maturity and liquidity controls measure the same credit quality, so each can look idle while
  they matter together. Only the row without controls drops them jointly.
- **The pre-period spread** is a sensitivity check. A small change does not make it a valid control.
- **The later-adoption rule** drops units whose firm is treated in a later cohort, at most four years after. It changes the
  treated firms as well as the controls, so a change is not evidence of contamination, and no change is not evidence
  against it. The headline keeps the larger sample until the firm-by-state exposure file allows the full rule; with the
  part available now the pooled effect is {num(x.pooled_effect['later_rule'])} instead of {num(x.pooled_effect['current'])}.
- **Placebo check.** Adding permuted, uninformative copies of controls moves the pooled effect by about {num(q.noise_sd.max())} log points
  (root mean square, larger of two sizes). The intervals include this noise. With it, {k} of {int(q.draws.sum())} placebo changes are
  called different from zero (limit {MAX_PLACEBO_REJECT}), {verdict}; without it, {int(q.rejections_without_noise_term.sum())} of {int(q.draws.sum())}.{optional}

`control_sets.csv` adds the average effect over years 0 to 4 and, for that sample, how well the controls predict treatment
(AUC) and the outcome among controls (out-of-fold R²), and the effective number of controls.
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
