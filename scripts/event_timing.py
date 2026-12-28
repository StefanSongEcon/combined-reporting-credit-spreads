"""Year 0 = passage year or first tax year? Estimates under three datings of the same stacks.

The main specification dates a cohort by the year its law passed. Welsch (2025, eqs. 5-7 and App. A) switches
treatment on in the year the law takes effect. This script keeps the clean-unit sample, the frozen footprint
shares, the pre-passage covariates and the estimators, and changes only the event clock and the base year:

    passage         year 0 = passage year,       base = year before passage   (main specification)
    effective       year 0 = first tax year,     base = year before that      (Welsch's convention)
    effective_prep  year 0 = first tax year,     base = year before passage

These three re-date the delivered passage-year stacks. Rebuilding the stacks on effective years also changes who
counts as treated or control, and needs firm_panel.csv and exposure_10k.csv. With those files in the repo root,
`fit rebuilt` does it (Welsch's convention throughout). That path was tested on invented data only.

The 2007 stack holds two effective years (Michigan 2008, West Virginia 2009). Its treated firms are split by the
share-weighted statutory rate T/A in a year when only that stack's states count: exactly Michigan's rate means
Michigan only, exactly West Virginia's means West Virginia only, and a value in between means both, dated by the
earlier law. Its controls enter both halves; folds and standard errors are grouped by firm.

Reads   data/derived/dml_panel.parquet, cr_events.csv, state_panel.csv, results/estimates.csv
Writes  data/derived/timing/*.parquet        influence functions (row-level, git-ignored)
        results/timing/estimates.csv         estimates and standard errors only, no unit counts
        results/timing/paths.png, docs/event_timing.md

Run     python scripts/event_timing.py fit passage | fit effective | fit effective_prep   (about 6 minutes each)
        python scripts/event_timing.py report
        python scripts/event_timing.py fit rebuilt      needs the pulled files; prints its estimates
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import dml_analysis as da  # noqa: E402  (registers the fixed-pair learner kinds)
import dml_cr as dc  # noqa: E402
from build_dml_dataset import X_RAW, XC  # noqa: E402

LEARNER, N_FOLDS, N_REP, SEED = "m=rf,l=rf", 5, 10, 0        # as for the README's yearly path
CACHE = REPO / "data" / "derived" / "timing"
RES = REPO / "results" / "timing"
VARIANTS = ("passage", "effective", "effective_prep")
YEARS = {"passage": range(-5, 5), "effective": range(-5, 4), "effective_prep": range(0, 4), "rebuilt": range(-5, 5)}
# Effective year 4 would rest on the two stacks without a lag (2009, 2011), so the effective paths stop at 3.
README_PATH = {-5: -0.138, -4: 0.030, -3: 0.120, -2: 0.073, 0: 0.007, 1: 0.013, 2: 0.327, 3: 0.337, 4: 0.264}


def clocks(h: pd.DataFrame) -> pd.DataFrame:
    """Adds `lag` (first tax year minus passage year) per unit; the 2007 controls are duplicated."""
    ev = pd.read_csv(REPO / "cr_events.csv")
    ev = ev[ev.state != "NM"].assign(lag=lambda d: d.effective - d.enacted)
    lags = ev.groupby("enacted").lag.agg(["min", "max"])
    mixed = lags.index[lags["min"] != lags["max"]].tolist()
    assert mixed == [2007], mixed
    out = [h[h.cohort != 2007].assign(lag=lambda d: d.cohort.map(lags["min"]), half=lambda d: d.cohort.astype(str))]

    s = h[h.cohort == 2007]
    rate = pd.read_csv(REPO / "state_panel.csv").set_index(["state", "year"]).tax_rate
    lag = ev.set_index("state").lag
    own = s[(s.D == 1) & (s.post == 1) & np.isclose(s.A, s.share_Se, atol=1e-9)].sort_values("year")
    own = own.drop_duplicates("unit").set_index("unit")
    r = own["T"] / own["A"]
    mi, wv = (own.year.map(lambda y, st=st: rate[(st, y)]) for st in ("MI", "WV"))
    assert (((r - mi) / (wv - mi)).between(-1e-9, 1 + 1e-9)).all(), "T/A outside the two states' rates"
    only_wv = r.index[np.isclose(r, wv, atol=1e-9)]
    assert set(own.index) == set(s[s.D == 1].unit), "a treated firm's state cannot be read off"
    for st, keep in (("MI", ~s.unit.isin(only_wv)), ("WV", (s.D == 0) | s.unit.isin(only_wv))):
        out.append(s[keep].assign(lag=lag[st], half="2007" + st))
    return pd.concat(out, ignore_index=True)


def rebuilt_stacks() -> pd.DataFrame:
    """Stacks built on effective years from the pulled inputs, without firms treated in an earlier cohort."""
    import run_analysis as ra
    panel, expo, _, policy = ra.load()
    ev = dc.load_events(REPO / "cr_events.csv", timing="effective", drop_states=["NM"])
    st = dc.build_stack_frozen(panel, expo, policy, ev, pre=5, post=4, verbose=False)
    first = st.firm.map(st[st.D == 1].groupby("firm").cohort.min())
    return st[~(first < st.cohort)]


def redate(h: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Long panel with `t` (event year), `y_base` (base-year outcome) and `after` / `before` indicators."""
    if variant in ("passage", "rebuilt"):
        p = h.assign(lag=0, half=h.cohort.astype(str))
    else:
        p = clocks(h)
    p = p.assign(uid=p.firm.astype(str) + "_" + p.half, t=p.rel_time - p.lag)
    base = p.lag * 0 - 1 if variant != "effective" else p.lag - 1          # in passage-year event time
    p["before"] = p.rel_time <= base
    p["after"] = p.t >= 0
    yb = p[p.rel_time == base].set_index("uid").y
    p["y_base"] = p.uid.map(yb)
    return p


def covariates(p: pd.DataFrame) -> pd.DataFrame:
    """Pre-passage means of the covariates, the same under every dating."""
    x = p[p.rel_time < 0].groupby("uid")[X_RAW].mean().add_prefix("pre_")
    meta = p.groupby("uid").agg(firm=("firm", "first"), cohort=("half", "first"), industry=("industry", "first"),
                                D=("D", "first"), share=("share_Se", "first"))
    return meta.join(x)


def table(p: pd.DataFrame, t: int | None) -> pd.DataFrame:
    """One row per unit. t = int: y in event year t minus y in the base year. t = None: mean after minus mean before."""
    if t is None:
        dy = p[p.after].groupby("uid").y.mean() - p[p.before].groupby("uid").y.mean()
    else:
        q = p[p.t == t].set_index("uid")
        dy = q.y - q.y_base
    return covariates(p).join(dy.rename("dY")).dropna(subset=["dY"]).reset_index()


def fit(variant: str) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    h = rebuilt_stacks() if variant == "rebuilt" else da.sample(da.load_panel(), "headline")
    p = redate(h, variant)
    rows, phis = [], []
    for t in [t for t in YEARS[variant] if variant == "effective_prep" or t != -1] + [None]:
        ld = table(p, t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = dc.dr_did_att(ld, XC, learner=LEARNER, n_folds=N_FOLDS, n_rep=N_REP, seed=SEED, return_phi=True)
        what = "after minus before" if t is None else f"year {t}"
        rows.append({"dating": variant, "measure": "dummy", "what": what, "theta": r["theta"], "se": r["se"]})
        phis.append(pd.DataFrame({"what": what, "firm": ld.firm, "phi": r["phi"] / len(ld)}))
        print(f"{variant} dummy {what}: {r['theta']:.4f} ({r['se']:.4f})", flush=True)
        if t is None:
            ld["share"] = np.where(ld.D == 1, ld.share, 0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = dc.plr(ld, XC, treat="share", learner="auto", n_folds=N_FOLDS, n_rep=N_REP, seed=SEED)
            rows.append({"dating": variant, "measure": "share", "what": what, "theta": s["theta"], "se": s["se"]})
            print(f"{variant} share {what}: {s['theta']:.4f} ({s['se']:.4f})", flush=True)
    pd.DataFrame(rows).to_parquet(CACHE / f"{variant}_est.parquet", index=False)
    pd.concat(phis).to_parquet(CACHE / f"{variant}_phi.parquet", index=False)


def combine() -> pd.DataFrame:
    """Adds means over event years, and differences between datings, with firm-clustered standard errors."""
    est = pd.concat([pd.read_parquet(CACHE / f"{v}_est.parquet") for v in VARIANTS], ignore_index=True)
    phi = pd.concat([pd.read_parquet(CACHE / f"{v}_phi.parquet").assign(dating=v) for v in VARIANTS])
    phi = phi.groupby(["dating", "what", "firm"]).phi.sum()
    dummy = est[est.measure == "dummy"].set_index(["dating", "what"])
    point = dummy.theta
    # scale each influence function to its reported SE, which also carries the spread across repetitions
    raw = np.sqrt((phi ** 2).groupby(level=["dating", "what"]).sum())
    phi = phi * (dummy.se / raw).reindex(phi.index.droplevel("firm")).to_numpy()

    got = {k: point[("passage", f"year {k}")] for k in README_PATH}
    bad = {k: (got[k], v) for k, v in README_PATH.items() if abs(got[k] - v) > 6e-4}
    assert not bad, f"passage path does not reproduce the README: {bad}"

    def lin(weights: dict) -> tuple[float, float]:
        th = sum(w * point[key] for key, w in weights.items())
        ph = pd.concat([w * phi.loc[key] for key, w in weights.items()], axis=1).fillna(0.0).sum(axis=1)
        return th, float(np.sqrt((ph ** 2).sum()))

    def mean(v: str, years) -> dict:
        return {(v, f"year {t}"): 1 / len(years) for t in years}

    def minus(a: dict, b: dict) -> dict:
        return {k: a.get(k, 0) - b.get(k, 0) for k in {*a, *b}}

    m = {v: mean(v, range(0, 4)) for v in VARIANTS}
    extra = [(v, "mean of years 0-3", m[v]) for v in VARIANTS]
    extra += [("passage", "mean of years 0-4", mean("passage", range(0, 5))),
              ("effective minus passage", "mean of years 0-3", minus(m["effective"], m["passage"])),
              ("effective_prep minus passage", "mean of years 0-3", minus(m["effective_prep"], m["passage"])),
              ("effective minus effective_prep", "mean of years 0-3", minus(m["effective"], m["effective_prep"]))]
    extra.append(("effective minus passage", "after minus before",
                  minus({("effective", "after minus before"): 1}, {("passage", "after minus before"): 1})))
    rows = []
    for v, what, w in extra:
        th, se = lin(w)
        rows.append({"dating": v, "measure": "dummy", "what": what, "theta": th, "se": se})
    return pd.concat([est, pd.DataFrame(rows)], ignore_index=True)


def figure(e: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    d = e[(e.measure == "dummy") & e.what.str.startswith("year ")].assign(t=lambda x: x.what.str[5:].astype(int))
    for ax, v, title in zip(axes, ("passage", "effective"),
                            ("Year 0 = year the law passed", "Year 0 = first tax year under the law")):
        g = pd.concat([d[d.dating == v][["t", "theta", "se"]],
                       pd.DataFrame({"t": [-1], "theta": [0.0], "se": [0.0]})]).sort_values("t")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(-0.5, color="0.6", lw=0.8, ls="--")
        ax.errorbar(g.t, g.theta, yerr=1.645 * g.se, fmt="o", color="#1f4e79", capsize=3)
        ax.set(title=title, xlabel="Years from year 0", xticks=range(-5, 5), xlim=(-5.5, 4.5))
    axes[0].set_ylabel("Effect on log credit spread")
    fig.tight_layout()
    fig.savefig(RES / "paths.png", dpi=180, metadata={"Software": None})


def document(e: pd.DataFrame) -> str:
    """docs/event_timing.md. Every sentence about a result is asserted against the estimates."""
    x = e.set_index(["dating", "measure", "what"])[["theta", "se"]]
    old = pd.read_csv(REPO / "results" / "estimates.csv").set_index(["spec", "estimator"])[["theta", "se"]]
    ev = pd.read_csv(REPO / "cr_events.csv").query("state != 'NM'")

    def c(v, what, measure="dummy"):
        if (v, measure, what) not in x.index:
            return "–"
        th, se = x.loc[(v, measure, what)]
        return f"{th:.3f} ({se:.3f})".replace("-", "−")

    def o(spec, est):
        th, se = old.loc[(spec, est)]
        return f"{th:.3f} ({se:.3f})".replace("-", "−")

    def z(v, what, measure="dummy"):
        th, se = x.loc[(v, measure, what)]
        return th / se

    P, E, B = VARIANTS
    m03, ab = "mean of years 0-3", "after minus before"
    assert abs(z(P, "year 0")) < 1 and abs(z(P, "year 1")) < 1 and abs(z(E, "year 0")) < 1 and abs(z(B, "year 0")) < 1
    assert all(z(P, f"year {t}") > 1.96 for t in (2, 3, 4)) and all(z(v, f"year {t}") > 1.96 for v in (E, B) for t in (1, 2))
    assert all(z(v, m03) > 1.96 for v in VARIANTS)
    assert all(abs(z(d, m03)) < 1.645 for d in ("effective minus passage", "effective_prep minus passage"))
    assert abs(z("effective minus passage", ab)) < 1.645
    assert abs(z(P, ab)) < 1.645 and z(E, ab) > 1.645
    assert all(abs(z(v, ab, "share")) < 1 for v in VARIANTS)
    assert all(1.645 < z(v, "year -2") for v in (P, E)) and x.loc[(E, "dummy", "year -2"), "theta"] > x.loc[(P, "dummy", "year -2"), "theta"]
    base_in_or_after = int((ev.effective - 1 >= ev.enacted).sum())

    path = "\n".join(f"| {str(t).replace('-', '−')} | " + " | ".join(
        "0 (base)" if t == -1 and v != B else c(v, f"year {t}") for v in VARIANTS) + " |" for t in range(-5, 5))
    dates = "\n".join(f"| {r.state} | {r.enacted} | {r.effective} |" for r in ev.itertuples())
    return f"""<!-- Generated by scripts/event_timing.py report. Edit the template there and rerun. -->

# Should year 0 be the year a law passed, or the year it took effect?

**For Stefan, to read and compare.** Our main specification counts years from the year each law *passed*. Welsch (2025),
whose design we follow, counts them from the year each law *took effect*. This note sets out the two conventions, shows
what changes in the estimates, and asks which one the paper should lead with. Nothing in the main specification changes
in this pull request.

## What the comparison shows

- **The rise stays in the same calendar years; its label moves.** This follows from re-dating the same stacks. Counted from passage, spreads show
  no detectable change in years 0 and 1 and are higher from year 2. Counted from the first tax year under the law, they
  show no detectable change in year 0 and are higher from year 1.
- **The average effect is positive under every dating.** Over years 0 to 3 it is {c(P, m03)} log points from passage and
  {c(E, m03)} from the first tax year (standard errors in parentheses). The difference, {c("effective minus passage", m03)},
  is not distinguishable from zero. For most firms the average from passage takes in one more year before the rise.
- **One summary number crosses the usual threshold, but the shift itself is not significant.** The average after minus
  the average before is {c(P, ab)} from passage, not distinguishable from zero at 90%, and {c(E, ab)} from the first tax
  year, which is. The difference between the two is {c("effective minus passage", ab)}.
- **The share measure shows no detectable effect under either dating.** This is so in the older sample as well.
- **The change is still a large one for the paper.** It would alter every headline number, the event-study figure, the
  cohort table and the wording of the main finding.

## The two conventions

| | Welsch (2025) | Our main specification |
|---|---|---|
| Year 0 | First year the law is in effect (printed p. 19; dates in App. D, p. 52) | Year the law passed (`docs/design.md` §3) |
| Dummy | One if the firm operates in a state that adopts; only the first reform a firm meets counts (pp. 19, 35) | Same rule, with the firm's state shares averaged over the five years before passage |
| Share × tax rate | Top rate × the firm's activity share, summed over states where combined reporting is in effect (eq. 7, p. 22; App. A, p. 44) | `T`: same product, summed over newly adopting states from the year of passage |
| Share only | Robustness (`CombinedAppt`) | `A`: the share, on the same passage clock |
| Source of the shares | Employment and sales by state (Data Axle) | State mentions in the 10-K |
| Firms hit by several reforms | Dummy: first reform only (p. 19). Continuous measure: unclear. App. A sums over all states in effect, but p. 36 says the main design does not allow repeated treatment and reports an untabulated test in which the measure rises with later reforms | Dummy: first reform only. `T` and `A`: later reforms inside the window are added |

Both kinds of measure are therefore already in our code. The shares enter as exposure regressors, not as instruments.
Our share measures depart from Welsch in switching on at passage. Whether they also depart in adding later reforms depends on
how Welsch's text is read (last row).

| State | Passed | First tax year in effect |
|---|---|---|
{dates}

`docs/design.md` and `docs/paper.md` chose passage on purpose, because bond prices can react when the news arrives, whereas
Welsch's main outcome, the volatility of return on assets, is realized only once the law applies.

## Results side by side

Outcome: log credit spread. Estimates are effects on treated firms against clean controls, with standard errors
clustered by firm in parentheses. Sample: the clean-unit sample of the README. Method: that of the README's yearly path
(doubly robust difference-in-differences, random forests).

| Year | (1) Year 0 = passage; base = year before passage | (2) Year 0 = first tax year; base = year before it (Welsch) | (3) Year 0 = first tax year; base = year before passage |
|---|---|---|---|
{path}
| Mean, years 0–3 | {c(P, m03)} | {c(E, m03)} | {c(B, m03)} |
| Mean, years 0–4 | {c(P, "mean of years 0-4")} | – | – |
| Mean after minus mean before | {c(P, ab)} | {c(E, ab)} | {c(B, ab)} |
| Share only, after minus before (per unit of share) | {c(P, ab, "share")} | {c(E, ab, "share")} | {c(B, ab, "share")} |

![Yearly effects under passage and effective dating, 90% intervals](../results/timing/paths.png)

Columns (2) and (3) stop at year 3, because year 4 would rest only on Wisconsin and D.C.
Their year 3 has no Vermont or West Virginia units, whose window ends earlier. Column (1), year 3, and columns
(2) and (3), year 2, cover the same calendar year for a state with a one-year gap. The share row uses the first reform only.
The average after minus before in column (1) differs slightly from the README's, which picks the learner by fit.
Welsch uses year −1 as the base for annual outcomes and year −3 for the three-year volatility measure (Figures 1 and 2);
spreads are annual, so column (2) uses year −1. The base year in column (2) falls in or after the year of passage for {base_in_or_after} of the {len(ev)} adoptions.

Rebuilding the stacks on effective years was done before only for the older sample, which still includes firms treated
in an earlier cohort (`results/estimates.csv`, average after minus average before):

| Measure | Passage | Effective |
|---|---|---|
| Dummy | {o("baseline", "DML DR-DiD (auto)")} | {o("effective-date timing", "DML DR-DiD (auto)")} |
| Share × tax rate `T` | {o("baseline", "DML PLR dose T (auto)")} | {o("effective-date timing", "DML PLR dose T (auto)")} |
| Share only `A` | {o("baseline", "DML PLR geo dose A (auto)")} | {o("effective-date timing", "DML PLR geo dose A (auto)")} |

## What this comparison cannot settle

- **Columns (2) and (3) re-date the existing stacks; they do not rebuild them.** Treated firms, controls, state shares and
  covariates stay as they are under passage dating. A rebuild changes which firms qualify, and it needs
  `firm_panel.csv` and `exposure_10k.csv`, which are not in the repository.
- **Neither dating separates the law from the financial crisis.** The calendar years are the same, and for the Texas
  firms the rise falls in 2008–2010 under both.
- **The years before the law are not flat under either dating.** The estimate for year −2 is {c(P, "year -2")} from passage
  and {c(E, "year -2")} from the first tax year; its 90% interval excludes zero in both.
- **Smaller standard errors are not a reason to choose a dating.** The choice should rest on what the paper means to estimate.

## The case for each

| | Year 0 = passage | Year 0 = first tax year |
|---|---|---|
| What it estimates | Response of spreads to news that the law is coming, plus its later operation | Response of spreads once firms are taxed under the law |
| For | Bond prices can move on news; the year before is free of any reaction to passage | Matches Welsch, so the two papers can be compared; matches the phrase "effect of the policy" |
| Against | Early years mix firms not yet under the law with firms under it | The base year can already contain a reaction to passage |

Column (3) is a middle route: it counts years from the first tax year but keeps a base year untouched by passage. It gives
nearly the same path as column (2), so in these data the choice of base matters little.

## Questions for Stefan

1. Which dating should the paper lead with: (1), (2) or (3)? The other would stay as a robustness table.
2. Did you choose passage for a reason beyond the one in `docs/design.md`?
3. Should the share measures switch on when the law takes effect, as in Welsch, and should they count later reforms?
4. Could you run the full rebuild? With the two input files in the repo root:

   ```bash
   python scripts/event_timing.py fit rebuilt
   ```

   It builds the stacks on effective years, drops firms treated in an earlier cohort, and prints the yearly path, the
   average and the share estimate. So far it has been tested on invented data only, not on the real input files.
"""


def report() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    e = combine()
    e.round(6).to_csv(RES / "estimates.csv", index=False)
    figure(e)
    (REPO / "docs" / "event_timing.md").write_text(document(e))
    print(e.round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit"] and sys.argv[2] in YEARS:
        fit(sys.argv[2])
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(__doc__)
