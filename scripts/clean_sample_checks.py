"""Crisis control and R&D split on the headline sample, with the delivered sample as a reproduction anchor.

Question  On the clean-unit sample (firms not treated in an earlier cohort), do the crisis-control specification (crisis_tests.py, spec C) and the R&D-intensity split
          (run_analysis.py, heterogeneity) survive the headline-sample rule?
Reads     data/derived/dml_panel.parquet (scripts/build_dml_dataset.py)
Writes    results/dml/clean_sample_checks.csv   aggregates only: theta, SE, t, units per sample and spec
Run       python scripts/clean_sample_checks.py   (about 10 minutes)
The delivered rows must reproduce results/crisis_tests.csv and results/heterogeneity.csv; the script
stops if they do not.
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
import crisis_tests as ct  # noqa: E402
import dml_analysis as da  # noqa: E402
import dml_cr as dc  # noqa: E402
import run_analysis as ra  # noqa: E402

warnings.filterwarnings("ignore")
OUT = REPO / "results" / "dml" / "clean_sample_checks.csv"
ANCHORS = {("crisis: DR-DiD with pre-period spread in X", "theta"): 0.1295415835251294,
           ("crisis: stacked FE OLS, cohort x year x pre-spread x n_states cells", "theta"): 0.1448950864057482,
           ("stacked FE OLS (paper eq. 5)", "theta"): 0.11453715892444667,
           ("R&D split: high minus low", "theta"): 0.3673869735947405}


def rows_for(name: str, st: pd.DataFrame) -> list[dict]:
    st = st.reset_index(drop=True)
    out = []

    def add(spec, theta, se, n):
        out.append({"sample": name, "spec": spec, "theta": theta, "se": se, "t": theta / se, "n_units": n})

    ld = dc.long_differences(st, ra.X_RAW, include_pre_y=True)
    r = dc.dr_did_att(ld, ra.XC + ["pre_y"], learner="auto", n_rep=ra.N_REP_MAIN)
    add("crisis: DR-DiD with pre-period spread in X", r["theta"], r["se"], r["n_units"])
    o = dc.stacked_fe_ols(st, "Dpost")
    add("stacked FE OLS (paper eq. 5)", o["theta"], o["se"], st.unit.nunique())
    oc = ct.fe_ols_crisis(st)
    add("crisis: stacked FE OLS, cohort x year x pre-spread x n_states cells", oc["theta"], oc["se"], oc["n_units"])

    ld = ra.make_ld(st)
    ld["rd_intensive"] = (ld.pre_rd_at > ld.loc[ld.pre_rd_at > 0, "pre_rd_at"].median()).astype(int)
    h = dc.subgroup_diff(ld, ra.XC, "rd_intensive", learner="auto", n_rep=ra.N_REP)
    n1 = int(ld.rd_intensive.sum())
    add("R&D split: low R&D intensity", h["theta_rd_intensive=0"], h["se_rd_intensive=0"], len(ld) - n1)
    add("R&D split: high R&D intensity", h["theta_rd_intensive=1"], h["se_rd_intensive=1"], n1)
    add("R&D split: high minus low", h["diff"], h["se_diff"], len(ld))
    return out


def main() -> None:
    panel = da.load_panel()
    rows = rows_for("delivered", panel) + rows_for("headline", da.sample(panel, "headline"))
    df = pd.DataFrame(rows)
    d = df[df["sample"] == "delivered"].set_index("spec")
    for (spec, col), ref in ANCHORS.items():
        assert np.isclose(d.loc[spec, col], ref, atol=5e-4), (spec, d.loc[spec, col], ref)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(OUT, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
