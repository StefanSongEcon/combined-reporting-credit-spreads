"""
export_coauthor_data.py -- analysis-ready data for the combined reporting -> credit spread design.

Reads results/stack_main.csv.gz (written by run_analysis.py, main specification) and writes
coauthor_data/:
  cr_spreads_panel.{csv,dta}     firm x cohort x year stacked panel (4,307 rows)
  cr_spreads_longdiff.{csv,dta}  one row per firm x cohort: the DML estimation sample (587 rows)

Each file has the outcome, the treatment (binary D and the share-based doses), and the
covariates. Control firms are the rows with D = 0.

Run: python3 export_coauthor_data.py
"""
from pathlib import Path

import pandas as pd

import dml_cr as dc

HERE = Path(__file__).resolve().parent
OUT = HERE / "coauthor_data"
OUT.mkdir(exist_ok=True)

FIRM_X = ["size", "book_lev", "mkt_lev", "mtb", "roa", "cash_at", "rd_at", "capx_at", "tang",
          "loss", "sales_growth", "age", "roa_vol", "maturity", "log_n_bonds", "log_volume"]
STATE_X = ["nw_tax_rate", "nw_unemp", "nw_gdp_growth", "nw_pre1990_cr", "n_states"]
X_RAW = FIRM_X + STATE_X          # same list as run_analysis.py

LABELS = {
    "gvkey": "Compustat gvkey",
    "cohort": "Adoption cohort (enactment year of the event)",
    "unit": "Stacked unit id = gvkey_cohort",
    "year": "Calendar year of bond trades (= Compustat fiscal year)",
    "rel_time": "Event time: year - cohort",
    "post": "1 if rel_time >= 0",
    "industry": "2-digit NAICS (N..) or SIC (S..) industry",
    "y": "Outcome: log firm credit spread (bps), TRACE",
    "spread_bps": "Firm credit spread, bps (winsorized 1/99)",
    "D": "Treatment: 1 = treated firm, 0 = clean control firm",
    "Dpost": "D x post",
    "share_Se": "Pre-period share of footprint in this cohort's adopting states",
    "A": "Dose: share in newly adopting states in force (treated only)",
    "T": "Dose: share x state tax rate, pp (treated only)",
    "dY": "Outcome: mean y post - mean y pre",
    "dT": "Dose change: mean T post - mean T pre",
    "dA": "Dose change: mean A post - mean A pre",
    "pre_y": "Pre-period mean of y",
    "size": "log total assets", "book_lev": "(dltt+dlc)/at", "mkt_lev": "debt/(debt+mve)",
    "mtb": "market-to-book equity", "roa": "oibdp/at", "cash_at": "che/at",
    "rd_at": "xrd/at (missing = 0)", "rd_miss": "1 if xrd missing", "capx_at": "capx/at",
    "tang": "ppent/at", "intan_at": "intan/at", "loss": "1 if ib < 0",
    "sales_growth": "sale growth", "age": "years since first Compustat record",
    "roa_vol": "sd of roa over t-4..t", "maturity": "avg remaining bond maturity, yrs",
    "log_n_bonds": "log number of traded bonds", "log_volume": "log annual trade volume",
    "nw_tax_rate": "Footprint-weighted state corporate tax rate",
    "nw_unemp": "Footprint-weighted state unemployment rate",
    "nw_gdp_growth": "Footprint-weighted state GDP growth",
    "nw_pre1990_cr": "Share of footprint in pre-1990 combined reporting states",
    "n_states": "Number of states in the 10-K footprint",
}
for c in X_RAW:
    LABELS[f"pre_{c}"] = ("Pre-period mean: " + LABELS[c])[:80]


def write(df: pd.DataFrame, stem: str):
    df.to_csv(OUT / f"{stem}.csv", index=False)
    lab = {c: LABELS.get(c, "")[:80] for c in df.columns}
    df.to_stata(OUT / f"{stem}.dta", write_index=False, variable_labels=lab, version=118)
    print(f"{stem}: {df.shape[0]:,} rows x {df.shape[1]} cols")


def main():
    st = pd.read_csv(HERE / "results/stack_main.csv.gz", dtype={"firm": str})
    st["Dpost"] = st.D * st.post
    st = st.rename(columns={"firm": "gvkey"})
    order = (["gvkey", "cohort", "unit", "year", "rel_time", "post", "industry",
              "y", "spread_bps", "D", "Dpost", "share_Se", "A", "T"]
             + X_RAW + ["rd_miss", "intan_at"])
    write(st[order].sort_values(["cohort", "gvkey", "year"]), "cr_spreads_panel")

    ld = dc.long_differences(st.rename(columns={"gvkey": "firm"}), X_RAW, include_pre_y=True)
    ld = ld.rename(columns={"firm": "gvkey"})
    order = (["gvkey", "cohort", "unit", "industry", "dY", "D", "dT", "dA", "pre_y"]
             + [f"pre_{c}" for c in X_RAW])
    # keep the row order of run_analysis.py: DML cross-fitting folds depend on it, so this
    # order reproduces the paper's DML estimates exactly (re-sorting moves them by ~0.005)
    write(ld[order], "cr_spreads_longdiff")


if __name__ == "__main__":
    main()
