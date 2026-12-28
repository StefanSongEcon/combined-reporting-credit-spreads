# scripts/ — DML extension

These scripts read WRDS-licensed data from `CR_DATA_DIR` (default: `../coauthor_data` relative to the repo
root). Row-level output goes only to the git-ignored `data/derived/`; the files they write to `results/` and
`README.md` hold aggregates only.

| Script | Question answered | Files written |
|---|---|---|
| `build_dml_dataset.py` | Builds the single analysis dataset: the stacked firm × cohort × year panel with unit flags (`f_headline` rule A, `f_prev_exposed` rule B, `f_thr_treat`, `f_thr_ctrl`, `f_balanced`, `f_texas_cohort`, cell-variation and thin-cohort flags). Source: Stefan's pulled `firm_panel.csv` + `exposure_10k.csv` in the repo root if present (stacks rebuilt with `dml_cr.build_stack_frozen` and required to reproduce the delivered panel row for row), otherwise the delivered `cr_spreads_panel.csv`. Checks: 587 units, 402 treated, README missing counts, and long differences equal to the delivered `cr_spreads_longdiff.csv`. `unit_table(panel, k)` derives the firm × cohort table used by every estimator. | `data/derived/dml_panel.parquet`, `data/derived/build_checks.txt` |
| `dml_analysis.py` | Library for the notebook: learner grid (OLS/logit, ridge/L2-logit, lasso/L1-logit, RF, HGB, auto) with out-of-fold nuisance fit, ESS and clipping; robustness samples; dynamic ATT(k) with one learner pair across k; cohort balance. Dose response: does the spread effect work on the extensive margin or scale with dose? `add_dose` (dose = frozen pre-period share × adoption-year rate), `plr_multi` (partially linear model with several treatments; one treatment reproduces `dml_cr.plr`), `two_treatment` (level α and within-treated slope β), `bin_att` (ATT by dose tercile, top-minus-bottom gap), `implied_att`, `metric_diff`, `rate_check`, `weight_mass`, `residual_by_dose`, `dose_response` (runs all checks). | via the notebook: `data/derived/analysis/dose_*.csv` |
| `test_dose_response.py` | Do the dose helpers compute what they claim? `plr_multi` with one treatment equals `dml_cr.plr` to 1e-10; two treatments recover a known level and slope on synthetic data; within-cohort terciles; the phi embedding keeps the subsample SE; the firm-clustered SE of each influence function equals the reported SE and, for two treatments, an independently built cluster sandwich. | none (prints PASS lines) |
| `../notebooks/analysis.ipynb` | Explore, static DR-DiD ATT across learners with out-of-fold R², robustness rows, dynamic ATT(k) (all units and balanced overlay), dose-response diagnostics, anchor check (auto θ = 0.1271 on the delivered sample). | `data/derived/analysis/*.csv`, `*.png` (git-ignored) |
| `smoke_test.py` | Does the environment reproduce the paper? Checks: OLS 0.1426 (cell FE, CRV1 gvkey); `doubleml.DoubleMLDID` equals `dml_cr.dr_did_att` on identical firm-grouped folds; no firm spans two folds; `dr_did_att` auto θ logged beside the base-env value 0.1271. | `data/derived/smoke_test.txt` |
| `report_stack_contamination.py` | How many clean controls were treated in an earlier cohort, and how does dropping them move the OLS benchmark? | `results/stack_contamination.md` (aggregates, counts below 5 suppressed, committed), `data/derived/stack_contamination_units.csv` (gvkey list, git-ignored) |
| `clean_sample_checks.py` | Do the crisis-control specification and the R&D-intensity split survive dropping firms treated in an earlier cohort? Reproduces the delivered-sample values in `results/crisis_tests.csv` and `results/heterogeneity.csv` first and stops if they differ. | `results/dml/clean_sample_checks.csv` (aggregates) |
| `emit_readme.py` | Writes the README findings block from the aggregate results; each qualitative sentence is asserted against the numbers, and a rerun gives byte-identical files. | `README.md` (between the findings markers), `results/dml/readme_numbers.csv`, `results/dml/att_dynamic.png`, `results/dml/sample_reconciliation.{csv,md}` (all delivered units vs the clean-unit sample; a record, not shown in the README) |
| `event_timing.py` | Does it matter whether year 0 is the year a law passed or its first tax year (Welsch's convention)? Re-dates the clean-unit stacks and refits the yearly path, the average and the share slope; `fit rebuilt` rebuilds the stacks on effective years and needs the pulled files. The main specification is unchanged. | `docs/event_timing.md`, `results/timing/estimates.csv` (estimates and standard errors only), `results/timing/paths.png`, `data/derived/timing/*.parquet` (git-ignored) |

Run order, from the repo root:

```bash
conda activate cr-dml
python scripts/build_dml_dataset.py
python scripts/smoke_test.py
python scripts/report_stack_contamination.py
python scripts/test_dose_response.py
jupyter nbconvert --execute --to notebook --output-dir notebooks/executed notebooks/analysis.ipynb   # kernel cr-dml, about 90 min at 10 repetitions; executed copy is git-ignored
python scripts/clean_sample_checks.py
python scripts/emit_readme.py
```

## Environment

```bash
conda env create -f environment.yml            # loose spec: python 3.14, conda-forge; doubleml==0.11.4 and pyfixest via pip
# exact versions used (macOS arm64 lock; other platforms use environment.yml): conda env create -f environment.lock.yml
conda activate cr-dml
python -m ipykernel install --user --name cr-dml
nbstripout --install                           # activates the committed .gitattributes filter: strips notebook outputs on git add (licensed data)
```

pyfixest is installed with pip because conda-forge has no pyfixest package.
