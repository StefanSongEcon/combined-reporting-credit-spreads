# Which controls does the spread effect need?

Written by `scripts/control_graph.py`; do not edit. The verdicts follow from the assumed edges in `edges.csv`, not from data. `roles.csv` gives the reason, timing and data status of each control. Symbols are defined in the last table.

## Answers

- **Current specification: not valid.** The 21 controls with industry and cohort indicators leave an open path: `D <- Foot -> Later -> dY`. Unlike control units, treated units are not screened on footprint in states that adopt later inside the window. The specification also lacks the credit rating and the tax changes in the firm's other footprint states.
- **Recommended specification: valid under the maintained edges.** Apply the later-adoption rule to both groups (drop units exposed to another adoption inside their own window; control units already meet it on their footprint before enactment), keep the current controls, and add the two missing ones.
  - Required: industry and cohort indicators (`Ind`); accounting ratios, size and age (`XF`); market leverage and market-to-book (`XM`); remaining bond maturity (`Mat`); number of bonds and trading volume (`Liq`); footprint-weighted unemployment and GDP growth (`Econ`); footprint-weighted corporate tax rate (`CIT`); credit rating measured before the pre-period window (`Rating`); tax changes during the window in the firm's other footprint states (`OthTax`).
  - Optional: footprint in states with combined reporting before 1990 (`CR90`); number of footprint states (`Nst`).
  - Forbidden: footprint-weighted house-price change (`HPrice`); pre-period mean of the log spread (`Ypre`).
- **Adding the pre-period spread makes it invalid.** It leaves an open path: `D <- Foot <- alpha -> Ypre <- eps_pre -> dY`. The pre-period spread depends on both the firm's credit type and the transitory pricing shock, so conditioning on it links the two.
- **Channel variables are never controls**, because they may carry the effect: the package's own tax-rate change; the change in state tax; the change in leverage; the change in cash; the change in risk-taking; the mix of bonds that trade after enactment (Mix). Only `Mix` is drawn in this graph; the others are excluded by definition.

Each new part is needed. Leaving one out of the recommended specification gives:

| Left out | Result |
|---|---|
| later-adoption rule (`Later`) | open path: `D <- Foot -> Later -> dY` |
| credit rating (`Rating`) | open path: `D <- Foot <- alpha -> Rating -> dY` |
| other-state tax changes (`OthTax`) | open path: `D <- Foot -> OthTax -> dY` |

## Dropping one assumption

Each assumption rules out the edges marked `threat` in `edges.csv`. Dropping it adds all of them.

| Dropped | Assumption | Verdicts | Recommended specification |
|---|---|---|---|
| A1 | parallel trends given the controls | no valid set of controls | open path: `D <- Foot <- alpha -> dY` |
| A2 | no anticipation, and footprint measured before enactment | no valid set of controls | conditions on a variable on or after a causal path: `CIT, Econ, Liq, Mat, Rating, Sel, XF, XM` |
| A3 | the package does not change which firms and years have spreads, and dropping out does not depend on credit type beyond the controls | no valid set of controls | open path: `D -> Sel <- Uf -> dY` |
| A4 | no regional shock related to footprint or adoption beyond the state controls | no valid set of controls | open path: `D <- Foot -> GeoShock -> dY` |
| A5 | the market, liquidity and rating controls do not share the transitory shock in pre-period spreads | no valid set of controls | open path: `D <- Foot <- alpha -> Liq <- eps_pre -> dY` |
| A6 | the package does not move local house prices | unchanged | valid |

None of the candidate controls can replace A1 to A5. A6 does not change the verdicts.

## Changing one edge

Of 79 single-edge changes, 21 leave no valid set of controls and 20 change the role of some controls while the recommended specification stays valid. The rest change no role.

Changes that leave no valid set:

| Added edge | Status in the graph | Recommended specification |
|---|---|---|
| `eps_pre -> XF` | assumed absent | open path: `D <- Foot <- alpha -> XF <- eps_pre -> dY` |
| `eps_pre -> Mat` | assumed absent | open path: `D <- Foot <- alpha -> Mat <- eps_pre -> dY` |
| `HPrice -> dY` | assumed absent | open path: `D <- Foot -> HPrice -> dY` |
| `alpha -> Avail` | assumed absent | open path: `D <- Foot <- alpha -> Avail -> dY` |
| `GeoShock -> OthTax` | assumed absent | open path: `D <- Foot -> OthTax <- GeoShock -> dY` |
| `GeoShock -> Later` | assumed absent | open path: `D <- Foot -> Later <- GeoShock -> dY` |
| `alpha -> dY` | threat A1 | open path: `D <- Foot <- alpha -> dY` |
| `D -> XM` | threat A2 | conditions on a variable on or after a causal path: `XM` |
| `D -> Econ` | threat A2 | conditions on a variable on or after a causal path: `Econ` |
| `D -> CIT` | threat A2 | conditions on a variable on or after a causal path: `CIT` |
| `D -> XF` | threat A2 | conditions on a variable on or after a causal path: `Sel, XF` |
| `D -> Mat` | threat A2 | conditions on a variable on or after a causal path: `Mat, Sel` |
| `D -> Liq` | threat A2 | conditions on a variable on or after a causal path: `Liq, Sel` |
| `D -> Rating` | threat A2 | conditions on a variable on or after a causal path: `Rating` |
| `D -> Sel` | threat A3 | open path: `D -> Sel <- Uf -> dY` |
| `alpha -> Sel` | threat A3 | open path: `D <- Foot <- alpha -> Sel <- Uf -> dY` |
| `Foot -> GeoShock` | threat A4 | open path: `D <- Foot -> GeoShock -> dY` |
| `Fiscal -> GeoShock` | threat A4 | open path: `D <- Adopt <- Fiscal -> GeoShock -> dY` |
| `eps_pre -> XM` | threat A5 | open path: `D <- Foot <- alpha -> XM <- eps_pre -> dY` |
| `eps_pre -> Liq` | threat A5 | open path: `D <- Foot <- alpha -> Liq <- eps_pre -> dY` |
| `eps_pre -> Rating` | threat A5 | open path: `D <- Foot <- alpha -> Rating <- eps_pre -> dY` |

Changes that move a role ("optional, improves precision": the control affects the outcome but not treatment):

| Change | New roles |
|---|---|
| add `Nst -> dY` | `Nst`: optional to required |
| add `CR90 -> dY` | `CR90`: optional to required |
| delete `alpha -> Foot` | `XF`, `XM`, `Mat`, `Liq`, `Rating`: required to optional, improves precision; `Ypre`: forbidden to optional |
| delete `alpha -> XF` | `XF`: required to optional, improves precision |
| delete `alpha -> XM` | `XM`: required to optional, improves precision |
| delete `alpha -> Mat` | `Mat`: required to optional, improves precision |
| delete `alpha -> Liq` | `Liq`: required to optional, improves precision |
| delete `alpha -> Rating` | `Rating`: required to optional, improves precision |
| delete `Foot -> OthTax` | `OthTax`: required to optional, improves precision |
| delete `Foot -> HPrice` | `HPrice`: forbidden to optional |
| delete `GeoShock -> HPrice` | `HPrice`: forbidden to optional |
| delete `Econ -> GeoShock` | `Econ`: required to optional |
| delete `alpha -> Ypre` | `Ypre`: forbidden to optional |
| delete `eps_pre -> Ypre` | `Ypre`: forbidden to optional |
| delete `eps_pre -> dY` | `Ypre`: forbidden to optional |
| delete `XM -> dY` | `XM`: required to optional |
| delete `Rating -> dY` | `Rating`: required to optional |
| delete `CIT -> dY` | `CIT`: required to optional |
| delete `OthTax -> dY` | `OthTax`: required to optional |
| delete `GeoShock -> dY` | `Econ`: required to optional; `HPrice`: forbidden to optional |

## One alternative structure

The maintained graph says that the pre-period state economy predicts later regional shocks. If instead an unobserved regional factor (`RegFactor`) drives both, the economy controls (`Econ`) become forbidden and the recommended specification fails: open path: `D <- Foot -> Econ <- RegFactor -> GeoShock -> dY`. Dropping `Econ` restores a valid set in that case.

## Symbols

`A -> B` means that A affects B. In a path, `A -> B <- C` is open only if B, or something B affects, is conditioned on (by a control or a sample rule); conditioning on any other node of a path closes it. "Observed" means measurable in principle; `roles.csv` says which data are in hand, that is, in the delivered dataset.

| Symbol | Meaning | Observed |
|---|---|---|
| `D` | treatment: the firm operates in a state of the cohort that adopts combined reporting | yes |
| `dY` | outcome: change in the log spread, post-period mean minus pre-period mean | yes |
| `Adopt` | the state's adoption decision | yes |
| `Foot` | the firm's footprint: its shares of 10-K state mentions before enactment | yes |
| `Fiscal` | fiscal and political conditions in the state | no |
| `alpha` | the firm's fixed, unobserved credit type | no |
| `eps_pre` | transitory shock to spreads inside the pre-period window | no |
| `GeoShock` | regional demand and credit shocks after enactment | no |
| `Uf` | firm-level shocks after enactment | no |
| `Ind` | industry and cohort | yes |
| `XF` | accounting ratios, size and age | yes |
| `XM` | market leverage and market-to-book | yes |
| `Mat` | remaining bond maturity | yes |
| `Liq` | number of bonds and trading volume | yes |
| `Econ` | footprint-weighted unemployment and GDP growth | yes |
| `CIT` | footprint-weighted corporate tax rate | yes |
| `CR90` | footprint in states with combined reporting before 1990 | yes |
| `Nst` | number of footprint states | yes |
| `Rating` | credit rating before the pre-period window | yes |
| `HPrice` | footprint-weighted house-price change | yes |
| `OthTax` | tax changes during the window in the firm's other footprint states | yes |
| `Ypre` | pre-period mean of the log spread | yes |
| `Later` | footprint in states that adopt later inside the event window | yes |
| `Sel` | the firm has spreads both before and after enactment | yes |
| `Avail` | which years of the window have spreads | yes |
| `Mix` | which bonds trade after enactment | yes |
