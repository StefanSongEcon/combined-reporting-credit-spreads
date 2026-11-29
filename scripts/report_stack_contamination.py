"""Stack-contamination report: firms treated in one cohort that reappear as clean controls later.

Writes results/stack_contamination.md (aggregates only, counts below 5 suppressed; safe to commit)
and data/derived/stack_contamination_units.csv (gvkey-level list, git-ignored, for coauthors with WRDS
access). Run after scripts/build_dml_dataset.py.
"""
from __future__ import annotations

from pathlib import Path

import sys

import pandas as pd
import pyfixest as pf

REPO = Path(__file__).resolve().parents[1]
DERIVED = REPO / "data" / "derived"
sys.path.insert(0, str(REPO / "scripts"))
from build_dml_dataset import unit_frame  # noqa: E402


def ols_cell(df: pd.DataFrame) -> tuple[float, float, int]:
    f = pf.feols("dY ~ D | cell", data=df, vcov={"CRV1": "gvkey"})
    return float(f.coef()["D"]), float(f.se()["D"]), int(f._N)


MIN_CELL = 5


def suppress(t: pd.DataFrame, col: str) -> pd.DataFrame:
    """Counts below MIN_CELL print as "<5" so no row describes an identifiable firm."""
    return t.assign(**{col: [f"<{MIN_CELL}" if v < MIN_CELL else str(v) for v in t[col]]})


def main() -> None:
    df = unit_frame()
    first = df[df.D == 1].groupby("gvkey").cohort.min().rename("first_treated_cohort")
    bad = df[df.ctrl_after_treated == 1].merge(first, left_on="gvkey", right_index=True)

    pairs = (bad.groupby(["first_treated_cohort", "cohort"]).size()
             .rename("control_rows").reset_index()
             .rename(columns={"cohort": "control_in_cohort"}))
    repeat = df[(df.D == 1) & (df.prev_treated == 1)]
    pairs_t = (repeat.merge(first, left_on="gvkey", right_index=True)
               .groupby(["first_treated_cohort", "cohort"]).size()
               .rename("treated_rows").reset_index()
               .rename(columns={"cohort": "treated_again_in_cohort"}))

    full = ols_cell(df)
    clean = ols_cell(df[df.ctrl_after_treated == 0])
    clean_all = ols_cell(df[df.prev_treated == 0])

    lines = [
        "# Stack contamination in the delivered long-difference data",
        "",
        "Emitted by `scripts/report_stack_contamination.py`. Aggregates only; the gvkey list is in",
        "`data/derived/stack_contamination_units.csv` (git-ignored, WRDS-derived).",
        "",
        "**Rule in the README.** A clean control has zero share in every state adopting before or during",
        "its cohort's window. A firm treated in an earlier cohort should therefore never be a control later.",
        "",
        f"**What the data show.** {bad.gvkey.nunique()} firms treated in an earlier cohort appear as "
        f"controls in a later cohort ({len(bad)} of {int((df.D == 0).sum())} control rows). "
        f"{repeat.gvkey.nunique()} firms are treated in more than one cohort ({len(repeat)} later treated rows).",
        "",
        "**Why it arises.** Each cohort's stack freezes a firm's footprint over that cohort's own",
        "pre-years [e-5, e-1] (`build_stack_frozen`). A firm whose 10-K stops listing an adopting state",
        "therefore looks unexposed in a later stack.",
        "",
        "**Typical case.** A firm with a small positive share in one cohort's adopting states is treated",
        "in that cohort and reappears as a clean control in a later cohort whose window contains the",
        "earlier enactment.",
        "",
        "**Lower bound.** Earlier treatment is detected only when the firm appears as a treated row in this",
        "file, so firms exposed earlier but absent from that stack are not counted.",
        "",
        f"## Control rows from previously treated firms, by cohort pair (counts below {MIN_CELL} suppressed)",
        "",
        suppress(pairs, "control_rows").to_markdown(index=False),
        "",
        f"## Treated rows of firms already treated earlier, by cohort pair (counts below {MIN_CELL} suppressed)",
        "",
        suppress(pairs_t, "treated_rows").to_markdown(index=False),
        "",
        "## Sensitivity of the long-difference OLS benchmark (dY ~ D | industry x cohort, CRV1 gvkey)",
        "",
        "| Sample | beta | SE | N |",
        "|---|---|---|---|",
        f"| Delivered | {full[0]:.4f} | {full[1]:.4f} | {full[2]} |",
        f"| Drop controls from previously treated firms | {clean[0]:.4f} | {clean[1]:.4f} | {clean[2]} |",
        f"| Drop all rows of previously treated firms (headline) | {clean_all[0]:.4f} | {clean_all[1]:.4f} | {clean_all[2]} |",
        "",
        "N counts rows after pyfixest drops singleton cells.",
    ]
    out = REPO / "results" / "stack_contamination.md"
    out.write_text("\n".join(lines) + "\n")
    bad[["gvkey", "first_treated_cohort", "cohort", "unit"]].to_csv(
        DERIVED / "stack_contamination_units.csv", index=False)
    print(f"wrote {out.relative_to(REPO)} and data/derived/stack_contamination_units.csv")


if __name__ == "__main__":
    main()
