# Stack contamination in the delivered long-difference data

Emitted by `scripts/report_stack_contamination.py`. Aggregates only; the gvkey list is in
`data/derived/stack_contamination_units.csv` (git-ignored, WRDS-derived).

**Rule in the README.** A clean control has zero share in every state adopting before or during
its cohort's window. A firm treated in an earlier cohort should therefore never be a control later.

**What the data show.** 19 firms treated in an earlier cohort appear as controls in a later cohort (40 of 185 control rows). 20 firms are treated in more than one cohort (21 later treated rows).

**Why it arises.** Each cohort's stack freezes a firm's footprint over that cohort's own
pre-years [e-5, e-1] (`build_stack_frozen`). A firm whose 10-K stops listing an adopting state
therefore looks unexposed in a later stack.

**Typical case.** A firm with a small positive share in one cohort's adopting states is treated
in that cohort and reappears as a clean control in a later cohort whose window contains the
earlier enactment.

**Lower bound.** Earlier treatment is detected only when the firm appears as a treated row in this
file, so firms exposed earlier but absent from that stack are not counted.

## Control rows from previously treated firms, by cohort pair (counts below 5 suppressed)

|   first_treated_cohort |   control_in_cohort | control_rows   |
|-----------------------:|--------------------:|:---------------|
|                   2004 |                2006 | <5             |
|                   2004 |                2008 | <5             |
|                   2004 |                2009 | <5             |
|                   2004 |                2011 | <5             |
|                   2004 |                2014 | <5             |
|                   2004 |                2015 | <5             |
|                   2004 |                2018 | <5             |
|                   2006 |                2007 | <5             |
|                   2006 |                2008 | <5             |
|                   2006 |                2009 | 5              |
|                   2007 |                2008 | <5             |
|                   2007 |                2009 | <5             |
|                   2007 |                2011 | <5             |
|                   2007 |                2014 | <5             |
|                   2007 |                2015 | <5             |
|                   2007 |                2018 | <5             |
|                   2008 |                2011 | <5             |
|                   2008 |                2014 | <5             |
|                   2008 |                2015 | <5             |
|                   2009 |                2011 | <5             |
|                   2009 |                2014 | <5             |
|                   2009 |                2018 | <5             |
|                   2011 |                2014 | <5             |

## Treated rows of firms already treated earlier, by cohort pair (counts below 5 suppressed)

|   first_treated_cohort |   treated_again_in_cohort | treated_rows   |
|-----------------------:|--------------------------:|:---------------|
|                   2004 |                      2006 | <5             |
|                   2004 |                      2007 | <5             |
|                   2004 |                      2008 | <5             |
|                   2006 |                      2007 | <5             |
|                   2006 |                      2008 | <5             |
|                   2006 |                      2009 | <5             |
|                   2006 |                      2011 | 5              |
|                   2006 |                      2018 | <5             |
|                   2007 |                      2011 | <5             |
|                   2007 |                      2014 | <5             |
|                   2011 |                      2014 | <5             |

## Sensitivity of the long-difference OLS benchmark (dY ~ D | industry x cohort, CRV1 gvkey)

| Sample | beta | SE | N |
|---|---|---|---|
| Delivered | 0.1426 | 0.0626 | 551 |
| Drop controls from previously treated firms | 0.1710 | 0.0677 | 516 |
| Drop all rows of previously treated firms (headline) | 0.1607 | 0.0675 | 499 |

N counts rows after pyfixest drops singleton cells.
