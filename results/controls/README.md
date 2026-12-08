# Controls for the spread effect

Written by `scripts/control_graph.py` (`edges.csv`, `roles.csv`, `graph_check.md`) and `scripts/control_report.py` (the
other files). Aggregates only.

The controls come from the causal graph, not from these estimates. The graph keeps all 21 current controls and the
industry and cohort dummies. It adds two controls that are not in the data yet, the credit rating before the window and
tax changes in the firm's other footprint states, and it rules out the pre-period spread. No row below satisfies the
graph, because every row lacks the two missing controls.

Effects are in log points, on the clean-unit sample (526 units; 506 under the later-adoption rule). The effect for years 2 to 4 is the equal-weight mean of
the three yearly estimates, each over the units observed that year. Random forests fit both nuisance models in every row.

| Row | Effect, years 2 to 4 (SE) | Change (95% interval) | Reading |
|---|---|---|---|
| Current controls | 0.309 (0.089) |  |  |
| Without accounting ratios | 0.292 (0.082) | -0.018 [-0.055, 0.019] | no detectable difference |
| Without market-based ratios | 0.301 (0.089) | -0.009 [-0.039, 0.021] | no detectable difference |
| Without bond maturity | 0.339 (0.093) | +0.030 [-0.006, 0.065] | no detectable difference |
| Without bond liquidity | 0.305 (0.097) | -0.004 [-0.052, 0.043] | no detectable difference |
| Without state economy | 0.340 (0.099) | +0.031 [-0.022, 0.083] | no detectable difference |
| Without state tax rate | 0.299 (0.088) | -0.010 [-0.039, 0.019] | no detectable difference |
| Without pre-1990 exposure and number of states | 0.294 (0.063) | -0.015 [-0.147, 0.117] | no detectable difference |
| Without industry | 0.308 (0.092) | -0.001 [-0.026, 0.024] | no detectable difference |
| No controls (cohort only) | 0.214 (0.081) | -0.095 [-0.260, 0.070] | no detectable difference |
| With pre-period spread (sensitivity only) | 0.322 (0.090) | +0.012 [-0.017, 0.041] | no detectable difference |
| Current controls, later-adoption rule | 0.287 (0.087) | -0.022 [-0.082, 0.038] | no detectable difference |
| With credit rating before the window |  |  | not estimable with the data in hand |
| With tax changes in other footprint states |  |  | not estimable with the data in hand |

How to read the table:

- **Differs** means that the 95% interval of the change excludes zero and the change is at least 0.045 log points, half the
  standard error of the pooled effect. The rule was fixed before the drop-one rows were run. It is not adjusted for
  the 11 comparisons. **Detectable but small** means that the interval excludes zero and the change is below 0.045.
- **No detectable difference** does not mean that a control is unnecessary; the interval shows what cannot be ruled out.
  Accounting, market-based, maturity and liquidity controls measure the same credit quality, so each can look idle while
  they matter together. Only the row without controls drops them jointly.
- **The pre-period spread** is a sensitivity check. A small change does not make it a valid control.
- **The later-adoption rule** drops units whose firm is treated in a later cohort, at most four years after. It changes the
  treated firms as well as the controls, so a change is not evidence of contamination, and no change is not evidence
  against it. The headline keeps the larger sample until the firm-by-state exposure file allows the full rule; with the
  part available now the pooled effect is 0.287 instead of 0.309.
- **Placebo check.** Adding permuted, uninformative copies of controls moves the pooled effect by about 0.009 log points
  (root mean square, larger of two sizes). The intervals include this noise. With it, 0 of 20 placebo changes are
  called different from zero (limit 2), so the readings stand; without it, 0 of 20.

`control_sets.csv` adds the average effect over years 0 to 4 and, for that sample, how well the controls predict treatment
(AUC) and the outcome among controls (out-of-fold R²), and the effective number of controls.
