# Controls for the spread effect

Written by `scripts/control_graph.py` (`edges.csv`, `roles.csv`, `graph_check.md`) and `scripts/control_report.py` (the
other files). Aggregates only.

The controls come from the causal graph, not from these estimates. The graph keeps all 21 current controls and the
industry and cohort dummies. It adds two controls that are not in the data yet, the credit rating before the window and
tax changes in the firm's other footprint states, and it rules out the pre-period spread. No row below satisfies the
graph, because every row lacks the two missing controls.

Effects are in log points, on the clean-unit sample (526 units; fewer in the four sample rows). The effect for years 2 to 4 is the equal-weight mean of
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
| Without firms treated in a later cohort | 0.287 (0.087) | -0.022 [-0.082, 0.038] | no detectable difference |
| Treated firms with no observed later footprint | 0.219 (0.081) | -0.090 [-0.217, 0.037] | no detectable difference |
| Treated firms with no later adoption by that year | 0.225 (0.079) | -0.084 [-0.203, 0.035] | no detectable difference |
| Treated firms with at most 5% later footprint | 0.240 (0.082) | -0.069 [-0.168, 0.030] | no detectable difference |
| With credit rating before the window |  |  | not estimable with the data in hand |
| With tax changes in other footprint states |  |  | not estimable with the data in hand |

How to read the table:

- **Differs** means that the 95% interval of the change excludes zero and the change is at least 0.045 log points, half the
  standard error of the pooled effect. **Detectable but small** means that the interval excludes zero and the change is
  below 0.045. The rule was written before the drop-one comparisons were computed; the estimates for the current
  controls, with the pre-period spread and without firms treated in a later cohort were known by then. The three
  rows based on later footprint were added after the other rows had been read. Nothing is adjusted for the 14 comparisons.
- **No detectable difference** does not mean that a control is unnecessary; the interval shows what cannot be ruled out.
  Accounting, market-based, maturity and liquidity controls measure the same credit quality under the graph, so each can
  look idle while they matter together. Only the row without controls drops them jointly.
- **The pre-period spread** is a sensitivity check. A small change does not make it a valid control.
- **The later-adoption rule** removes 229 of the 381 treated units. The graph requires zero footprint in states that adopt
  after the unit's own cohort, inside its window. Footprint is frozen before enactment. The sample already requires this
  of control units; the row with no observed later footprint requires it of treated units too. 152 remain, 93 of them
  in the 2006 Texas cohort, and the effect for years 2 to 4 is 0.219 (SE 0.081), with a 95% interval from 0.06 to 0.38.
  - With all treated units, the estimate is the effect of every adoption that has reached a treated firm by that year: its
    cohort's and the later ones. Later adoptions have reached 37%, 54%, 64% and 69% of the treated units observed in
    years 1, 2, 3 and 4, so the path by year is not the response to one adoption. Under the rule, the estimate is the
    effect of one cohort's adoption on firms with no footprint in the later states.
  - Either reading needs conditions of its own: with all treated units, later adoptions that firms do not anticipate and
    that are unrelated to their spread trends given the controls; under the rule, no spillover from later adoptions to
    firms without footprint there.
  - The two samples hold different firms, so the change does not measure what later adoptions add, and "no detectable
    difference" does not mean that the rule is harmless to skip.
  - 54 of the 152 remaining units leave the data before the last adoption in their window. A treated firm with later
    footprint stays only if it leaves first, and control firms are not selected this way: 59% of the remaining treated
    units have a spread in year 4, against 86% of those removed and 74% of control units. The next row avoids this.
    For each year it keeps the treated units that no later adoption has reached by then, whether or not they leave
    afterwards, and gives 0.225 (SE 0.079). It assumes that later adoptions are not anticipated.
  - New Mexico's 2019 law falls inside the windows of the 2015 and 2018 cohorts. The paper excludes it, so neither group
    is screened on it.
  - Allowing up to 5% of footprint in later states keeps 252 treated units and gives 0.240 (SE 0.082).
  - The row without firms treated in a later cohort uses footprint measured after enactment as well, so it is a different
    rule. It misses most firms with later footprint, because a firm with footprint in an earlier adopter does not count as
    treated in a later cohort.
  - The headline keeps all treated units until the main sample is decided.
- **The optional controls** stay in, as stated before the comparisons were read: once the missing controls, the
  later-adoption rule and footprint frozen before enactment are in, keeping them is valid even if one of them affects
  spread changes directly, and dropping them is not. Without them the
  standard error falls from 0.089 to 0.063, and
  the average effect goes from 0.124 (SE 0.086) to 0.163 (SE 0.058). The fall in the standard error is not
  explained yet; the effective number of controls also falls, from 53 to 39.
- **Placebo check.** Adding permuted, uninformative copies of controls moves the pooled effect by about 0.009 log points
  (root mean square, larger of two sizes). The intervals include this noise as a margin. With it, 0 of 20 placebo changes
  are called different from zero (limit 2), so the readings stand; without it, 0 of 20. The check would catch
  intervals that are too narrow; for uninformative controls these are too wide.

`control_sets.csv` adds the average effect over years 0 to 4 and, for that sample, how well the controls predict treatment
(AUC) and the outcome among controls (out-of-fold R²), and the effective number of controls. Its average effects,
0.124 with the current controls and 0.104 with the pre-period spread, differ from 0.128 and 0.124 in the
main README, because the main README lets the code choose the learner and this table fixes random forests.
