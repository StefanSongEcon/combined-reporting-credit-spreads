"""Causal graph for the choice of controls: which controls does the spread effect need, and which must stay out?

Question  Given a stated list of causal edges, which sets of controls identify the effect of the adoption
          package on the change in log spreads, is the current specification one of them, and which answers
          depend on which edge or assumption?
Reads     run_analysis.py (the control lists FIRM_X and STATE_X, parsed as text; no data are read)
Writes    results/controls/edges.csv        every edge with its reason and status
          results/controls/roles.csv        one row per candidate control block, plus the later-adoption sample rule
          results/controls/graph_check.md   summary of the verdicts
Run       python scripts/control_graph.py   (under a minute; standard library only)

Method: for each graph, every subset of the 13 candidate blocks is tested with the generalized adjustment
criterion (Perkovic, Textor, Kalisch and Maathuis 2018, Journal of Machine Learning Research 18(220)), with
the sample rules always conditioned on. A block is required if it is in every valid set and forbidden if it is
in none. If no set is valid, the effect is not identified by adjustment. The verdicts follow from the edges;
they are not estimates. Known-answer tests run first, and the script stops if a statement in graph_check.md
no longer follows from the edges.
"""
from __future__ import annotations

import ast
import csv
from collections import deque
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "controls"

TREAT, OUT = "D", "dY"
CANDIDATES = ["Ind", "XF", "XM", "Mat", "Liq", "Econ", "CIT", "CR90", "Nst", "Rating", "HPrice", "OthTax", "Ypre"]
CURRENT_Z = {"Ind", "XF", "XM", "Mat", "Liq", "Econ", "CIT", "CR90", "Nst"}
CURRENT_R = {"Sel"}
# Later is a sample rule (units with Later > 0 are dropped in both groups), not a control: the sample holds no control
# unit with Later > 0, so there is nothing to compare exposed treated units with.
REC_R = {"Sel", "Later"}

NODES = {  # symbol: (meaning, observed)
    "D": ("treatment: the firm operates in a state of the cohort that adopts combined reporting", "yes"),
    "dY": ("outcome: change in the log spread, post-period mean minus pre-period mean", "yes"),
    "Adopt": ("the state's adoption decision", "yes"),
    "Foot": ("the firm's footprint: its shares of 10-K state mentions before enactment", "yes"),
    "Fiscal": ("fiscal and political conditions in the state", "no"),
    "alpha": ("the firm's fixed, unobserved credit type", "no"),
    "eps_pre": ("transitory shock to spreads inside the pre-period window", "no"),
    "GeoShock": ("regional demand and credit shocks after enactment", "no"),
    "Uf": ("firm-level shocks after enactment", "no"),
    "Ind": ("industry and cohort", "yes"),
    "XF": ("accounting ratios, size and age", "yes"),
    "XM": ("market leverage and market-to-book", "yes"),
    "Mat": ("remaining bond maturity", "yes"),
    "Liq": ("number of bonds and trading volume", "yes"),
    "Econ": ("footprint-weighted unemployment and GDP growth", "yes"),
    "CIT": ("footprint-weighted corporate tax rate", "yes"),
    "CR90": ("footprint in states with combined reporting before 1990", "yes"),
    "Nst": ("number of footprint states", "yes"),
    "Rating": ("credit rating before the pre-period window", "yes"),
    "HPrice": ("footprint-weighted house-price change", "yes"),
    "OthTax": ("tax changes during the window in the firm's other footprint states", "yes"),
    "Ypre": ("pre-period mean of the log spread", "yes"),
    "Later": ("footprint in states that adopt later inside the event window", "yes"),
    "Sel": ("the firm has spreads both before and after enactment", "yes"),
    "Avail": ("which years of the window have spreads", "yes"),
    "Mix": ("which bonds trade after enactment", "yes"),
}

# Maintained edges: (from, to, reason).
MAINTAINED = [
    ("Fiscal", "Adopt", "states adopt under fiscal and political pressure"),
    ("Adopt", "D", "D is footprint in the cohort's adopting states"),
    ("Foot", "D", "D is footprint in the cohort's adopting states"),
    ("Ind", "Foot", "industry shapes where firms operate"),
    ("alpha", "Foot", "unobserved credit type can correlate with location (energy firms in Texas)"),
    ("Ind", "XF", "industry shapes accounting ratios"),
    ("alpha", "XF", "credit type shows in leverage, profitability and size"),
    ("alpha", "XM", "credit type shows in market leverage and market-to-book"),
    ("alpha", "Mat", "credit type shapes debt maturity"),
    ("alpha", "Liq", "credit type shapes the number of bonds and their trading"),
    ("alpha", "Rating", "ratings measure credit type"),
    ("Foot", "Econ", "state controls are footprint-weighted"),
    ("Fiscal", "Econ", "fiscal conditions and the state economy move together"),
    ("Foot", "CIT", "state controls are footprint-weighted"),
    ("Fiscal", "CIT", "rates are set under fiscal conditions"),
    ("Foot", "CR90", "state controls are footprint-weighted"),
    ("Foot", "Nst", "the number of states counts footprint states"),
    ("Foot", "Later", "footprint in states adopting inside the window"),
    ("Foot", "OthTax", "footprint in other states that change taxes after enactment"),
    ("Foot", "HPrice", "footprint in states with large house-price falls"),
    ("GeoShock", "HPrice", "house prices measure part of the regional shock"),
    ("Econ", "GeoShock", "the pre-period state economy predicts later regional shocks"),
    ("alpha", "Ypre", "credit type sets the spread level"),
    ("Ind", "Ypre", "spread levels differ by industry"),
    ("eps_pre", "Ypre", "the transitory pricing shock falls inside the pre-period window"),
    ("D", "dY", "the effect of the package"),
    ("eps_pre", "dY", "the pre-period mean enters the change with a minus sign (mean reversion)"),
    ("Ind", "dY", "spread trends differ by industry"),
    ("XF", "dY", "fundamentals predict spread changes, as in 2008-10"),
    ("XM", "dY", "market leverage predicts spread changes"),
    ("Mat", "dY", "maturity shapes spread changes through the term structure"),
    ("Liq", "dY", "liquidity premia move with market conditions"),
    ("Rating", "dY", "spread changes in stress years differ by rating"),
    ("CIT", "dY", "the pre-period tax level shapes the later cash-flow path"),
    ("OthTax", "dY", "tax changes in other footprint states move cash flows"),
    ("Later", "dY", "later adoptions are treatments too"),
    ("GeoShock", "dY", "regional demand and credit shocks move spreads"),
    ("Uf", "dY", "firm-level shocks after enactment move spreads"),
    ("Avail", "dY", "the change averages over the years with spreads"),
    ("Ind", "Avail", "the cohort's calendar years determine TRACE coverage"),
    ("Liq", "Avail", "thinly traded firms have gaps"),
    ("Mat", "Avail", "bonds mature inside the window"),
    ("Uf", "Avail", "firms stop trading after shocks"),
    ("D", "Mix", "the package can change new issuance and maturity"),
    ("Mix", "dY", "the firm-year spread averages over the bonds that trade"),
    ("Mat", "Mix", "maturing bonds leave the mix"),
    ("Uf", "Mix", "shocks change issuance"),
    ("Mat", "Sel", "bonds maturing before the post-period leave no post-period spread"),
    ("Liq", "Sel", "thinly traded firms drop out"),
    ("XF", "Sel", "distress and size predict whether bonds keep trading"),
    ("Uf", "Sel", "default, repayment or merger after enactment ends trading"),
]

# Threat edges. Each assumption rules out the edges listed under it.
THREATS = {
    "A1": ("parallel trends given the controls", [
        ("alpha", "dY", "spread trends depend on unobserved credit type beyond the controls")]),
    "A2": ("no anticipation, and footprint measured before enactment", [
        ("D", "XM", "equity prices anticipate the package in the last pre-period year"),
        ("D", "Ypre", "spreads anticipate the package"),
        ("D", "Econ", "state controls use footprint carried from 10-Ks filed at or after enactment"),
        ("D", "CIT", "state controls use footprint carried from 10-Ks filed at or after enactment"),
        ("D", "CR90", "state controls use footprint carried from 10-Ks filed at or after enactment"),
        ("D", "Nst", "state counts use footprint carried from 10-Ks filed at or after enactment"),
        ("D", "XF", "accounting ratios in the last pre-period year respond to the package"),
        ("D", "Mat", "issuers reshape maturity ahead of the package"),
        ("D", "Liq", "trading in the last pre-period year responds to the package"),
        ("D", "Rating", "pre-period ratings anticipate the package")]),
    "A3": ("the package does not change which firms and years have spreads, and dropping out does not depend on "
           "credit type beyond the controls", [
        ("D", "Sel", "the package changes whether bonds still trade after enactment"),
        ("alpha", "Sel", "dropping out depends on credit type beyond the controls"),
        ("D", "Avail", "the package changes which years have spreads")]),
    "A4": ("no regional shock related to footprint or adoption beyond the state controls", [
        ("Foot", "GeoShock", "footprint loads on regional shocks not predicted by the pre-period economy"),
        ("Fiscal", "GeoShock", "adopting states face worse later shocks")]),
    "A5": ("the market, liquidity and rating controls do not share the transitory shock in pre-period spreads", [
        ("eps_pre", "XM", "equity prices share the transitory shock"),
        ("eps_pre", "Liq", "trading volume shares the transitory shock"),
        ("eps_pre", "Rating", "ratings respond to the transitory shock")]),
    "A6": ("the package does not move local house prices", [
        ("Adopt", "HPrice",
         "the package is capitalised into house prices (Texas cut school property taxes in 2006)")]),
}

# Edges assumed absent: (from, to, why it is left out). The flip table adds them one at a time.
ABSENT = [
    ("Nst", "dY", "the number of states matters only through size and industry"),
    ("CR90", "dY", "earlier combined-reporting exposure shifts levels, not changes"),
    ("eps_pre", "XF", "accounting ratios do not share the transitory pricing shock"),
    ("eps_pre", "Mat", "maturity does not respond to transitory pricing shocks"),
    ("Adopt", "OthTax", "other states' tax changes are not responses to the cohort's adoption"),
    ("HPrice", "dY", "house prices matter only as a measure of the regional shock"),
    ("alpha", "Avail", "gaps in trading do not depend on credit type beyond the controls"),
    ("GeoShock", "OthTax", "other states' tax changes in the window do not respond to the regional shocks"),
    ("GeoShock", "Later", "adoptions inside the window do not respond to the regional shocks"),
]

# Channel variables: possible routes from the package to spreads, so never controls in the spread regression.
CHANNEL_VARIABLES = [
    "the package's own tax-rate change",
    "the change in state tax",
    "the change in leverage",
    "the change in cash",
    "the change in risk-taking",
    "the mix of bonds that trade after enactment (Mix)",
]

BLOCK_OF = {**{v: "XF" for v in ["size", "book_lev", "roa", "cash_at", "rd_at", "capx_at", "tang", "loss",
                                 "sales_growth", "age", "roa_vol"]},
            "mkt_lev": "XM", "mtb": "XM", "maturity": "Mat", "log_n_bonds": "Liq", "log_volume": "Liq",
            "nw_unemp": "Econ", "nw_gdp_growth": "Econ", "nw_tax_rate": "CIT", "nw_pre1990_cr": "CR90",
            "n_states": "Nst"}

PRE = "mean over the pre-period years c-5 to c-1 (c = enactment year of the cohort)"
PRE_STATE = PRE + "; a year without a usable 10-K borrows footprint from a filing up to two years away"
REBUILD = "in hand; the rebuild from pre-enactment footprint needs the firm-by-state exposure file"
# block: (plain name, reason, when measured, data status). Variables and roles are filled in by the script.
ROLE_TEXT = {
    "Ind": ("industry and cohort indicators",
            "Industry shapes both where firms operate and how their spreads change.",
            "fixed for each firm and cohort", "in hand"),
    "XF": ("accounting ratios, size and age",
           "They carry the firm's unobserved credit type, which can correlate with location, and they predict "
           "spread changes.", PRE, "in hand"),
    "XM": ("market leverage and market-to-book",
           "They carry credit type and predict spread changes, but are valid only if they do not share the "
           "transitory shock in pre-period spreads (A5).", PRE, "in hand"),
    "Mat": ("remaining bond maturity",
            "Maturity carries credit type and shapes spread changes through the term structure.", PRE, "in hand"),
    "Liq": ("number of bonds and trading volume",
            "They carry credit type and liquidity premia, but are valid only if they do not share the transitory "
            "shock in pre-period spreads (A5).", PRE, "in hand"),
    "Econ": ("footprint-weighted unemployment and GDP growth",
             "The pre-period state economy predicts the later regional shocks that move spreads.",
             PRE_STATE, REBUILD),
    "CIT": ("footprint-weighted corporate tax rate",
            "The pre-period tax level depends on footprint and shapes the later cash-flow path.",
            PRE_STATE, REBUILD),
    "CR90": ("footprint in states with combined reporting before 1990",
             "It is related to treatment through footprint but has no assumed effect on spread changes, so adjusting "
             "is valid but can cost precision and overlap.", PRE_STATE, REBUILD),
    "Nst": ("number of footprint states",
            "It is related to treatment through footprint but has no assumed effect on spread changes, so adjusting "
            "is valid but can cost precision and overlap.", PRE_STATE, REBUILD),
    "Rating": ("credit rating measured before the pre-period window",
               "Ratings measure credit type, and spread changes in stress years differ by rating.",
               "before c-5, so that it neither anticipates the package nor shares the transitory shock in "
               "pre-period spreads", "not in hand; coverage to be checked"),
    "HPrice": ("footprint-weighted house-price change",
               "House prices respond to both footprint and the regional shock, so conditioning on them opens a path "
               "between the two.", "window to be set for each cohort; robustness check only",
               "not in hand; needs public house-price indices and the firm-by-state exposure file"),
    "OthTax": ("tax changes during the window in the firm's other footprint states",
               "Footprint determines which other states' tax changes reach the firm, and those changes move its "
               "cash flows.", "c to c+4, weighted by footprint measured before c",
               "not in hand; needs public state tax rates and the firm-by-state exposure file"),
    "Ypre": ("pre-period mean of the log spread",
             "Conditioning on it opens a path through the firm's unobserved credit type and the transitory shock in "
             "pre-period spreads.", PRE, "in hand; sensitivity check only"),
}
NEW_VARIABLES = {"Ind": "industry; cohort", "Ypre": "pre_y"}  # blocks outside FIRM_X and STATE_X that have code names
LATER_ROW = ("Later", "A minus share_Se", "later-adoption rule: drop units exposed to another adoption inside their own window",
             "sample rule", "no",
             "Later adoptions are treatments too and depend on the same footprint, so exposed units leave both the "
             "treated and the control group; the current sample already requires this of control units, not of treated units.",
             "footprint measured before c; adoptions from c+1 to c+4",
             "in hand up to each treated unit's last observed year; the firm-by-state exposure file would complete it")


# ---------- graph helpers ----------
def children(edges, v):
    return {b for a, b in edges if a == v}


def descendants(edges, v):
    out, stack = set(), [v]
    while stack:
        for c in children(edges, stack.pop()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def ancestors(edges, vs):
    """The nodes vs and everything upstream of them."""
    pa = {}
    for a, b in edges:
        pa.setdefault(b, []).append(a)
    out, stack = set(vs), list(vs)
    while stack:
        for p in pa.get(stack.pop(), ()):
            if p not in out:
                out.add(p)
                stack.append(p)
    return out


def is_acyclic(nodes, edges):
    indeg = {v: 0 for v in nodes}
    for _, b in edges:
        indeg[b] += 1
    queue = [v for v in nodes if indeg[v] == 0]
    seen = 0
    while queue:
        v = queue.pop()
        seen += 1
        for c in children(edges, v):
            indeg[c] -= 1
            if indeg[c] == 0:
                queue.append(c)
    return seen == len(nodes)


def d_separated(edges, xs, ys, zs):
    """Are xs and ys d-separated given zs? Moralised ancestral graph test."""
    xs, ys, zs = set(xs), set(ys), set(zs)
    anc = ancestors(edges, xs | ys | zs)
    und, pa = {v: set() for v in anc}, {v: set() for v in anc}
    for a, b in edges:
        if a in anc and b in anc:
            und[a].add(b)
            und[b].add(a)
            pa[b].add(a)
    for v in anc:
        for p, q in combinations(pa[v], 2):
            und[p].add(q)
            und[q].add(p)
    seen, stack = set(xs), list(xs)
    while stack:
        v = stack.pop()
        if v in ys:
            return False
        for w in und[v]:
            if w not in seen and w not in zs:
                seen.add(w)
                stack.append(w)
    return True


# ---------- generalized adjustment criterion ----------
def causal_nodes(edges, x, y):
    return descendants(edges, x) & ancestors(edges, {y})


def forbidden(edges, x, y):
    """x, every node on a causal path from x to y, and the descendants of those nodes."""
    out = {x}
    for w in causal_nodes(edges, x, y):
        out |= {w} | descendants(edges, w)
    return out


def noncausal_graph(edges, x, y):
    """The graph without the first edge of every causal path from x to y."""
    cn = causal_nodes(edges, x, y)
    return {(a, b) for a, b in edges if not (a == x and b in cn)}


def adjust_ok(edges, z, r=(), x=TREAT, y=OUT):
    """(valid, reason if not) for controls z and sample rules r."""
    cond = set(z) | set(r)
    bad = cond & forbidden(edges, x, y)
    if bad:
        return False, "conditions on a variable on or after a causal path: " + ", ".join(sorted(bad))
    g = noncausal_graph(edges, x, y)
    if d_separated(g, {x}, {y}, cond):
        return True, ""
    return False, "open path: " + " ".join(open_path(g, x, y, cond))


def open_path(edges, x, y, z):
    """One shortest open path from x to y given z; ties are broken by node name."""
    pa, ch = {}, {}
    for a, b in edges:
        ch.setdefault(a, set()).add(b)
        pa.setdefault(b, set()).add(a)
    anc_z = ancestors(edges, set(z))
    start = (x, "up")
    prev, q = {start: None}, deque([start])
    while q:
        v, d = q.popleft()
        if v == y:
            path, s = [], (v, d)
            while s is not None:
                path.append(s)
                s = prev[s]
            path.reverse()
            out = [path[0][0]]
            for b, db in path[1:]:
                out += ["<-" if db == "up" else "->", b]
            return out
        nxt = []
        if d == "up" and v not in z:
            nxt = [(p, "up") for p in sorted(pa.get(v, ()))] + [(c, "down") for c in sorted(ch.get(v, ()))]
        elif d == "down":
            nxt = ([(c, "down") for c in sorted(ch.get(v, ()))] if v not in z else []) + \
                  ([(p, "up") for p in sorted(pa.get(v, ()))] if v in anc_z else [])
        for s in nxt:
            if s not in prev:
                prev[s] = (v, d)
                q.append(s)
    return ["(none)"]


def known_answer_tests():
    def ok(edges, z=(), r=()):
        return adjust_ok(edges, z, r, x="X", y="Y")[0]

    confounder = {("C", "X"), ("C", "Y"), ("X", "Y")}
    assert not ok(confounder) and ok(confounder, {"C"})
    m_graph = {("U1", "X"), ("U1", "M"), ("U2", "M"), ("U2", "Y"), ("X", "Y")}
    assert ok(m_graph) and not ok(m_graph, {"M"})
    butterfly = m_graph | {("M", "X"), ("M", "Y")}
    assert not ok(butterfly) and not ok(butterfly, {"M"}) and ok(butterfly, {"M", "U1"})
    selection = {("X", "S"), ("U", "S"), ("U", "Y"), ("X", "Y")}
    assert ok(selection) and not ok(selection, r={"S"})
    mediator = {("X", "M"), ("M", "Y"), ("X", "Y")}
    assert ok(mediator) and not ok(mediator, {"M"})
    off_path = {("X", "W"), ("X", "Y")}  # a descendant of X off every causal path is allowed by the criterion
    assert ok(off_path, {"W"})


# ---------- classification ----------
def edges_of(rows):
    return {(a, b) for a, b, _ in rows}


def classify(edges, r=frozenset(REC_R)):
    """All valid adjustment sets, the minimal ones, and a verdict for each candidate block."""
    bad, g = forbidden(edges, TREAT, OUT), noncausal_graph(edges, TREAT, OUT)  # adjust_ok without the open-path search
    valid = [set(z) for k in range(len(CANDIDATES) + 1) for z in combinations(CANDIDATES, k)
             if not bad & (set(z) | r) and d_separated(g, {TREAT}, {OUT}, set(z) | r)]
    minimal = [z for z in valid if not any(w < z for w in valid)]
    no_d = {(a, b) for a, b in edges if TREAT not in (a, b)}
    an_y, an_d = ancestors(no_d, {OUT}), ancestors(edges, {TREAT})
    verdict = {}
    for b in CANDIDATES:
        if not valid:
            verdict[b] = "unidentified"
        elif all(b in z for z in valid):
            verdict[b] = "required"
        elif not any(b in z for z in valid):
            verdict[b] = "forbidden"
        elif b in an_y and b not in an_d:
            verdict[b] = "allowed: precision"
        elif b in an_d and b not in an_y:
            verdict[b] = "allowed: avoid"
        else:
            verdict[b] = "allowed: neutral"
    return valid, minimal, verdict


def headline_controls():
    """The controls of the headline specification, in order, read from run_analysis.py (FIRM_X, STATE_X)."""
    tree = ast.parse((REPO / "run_analysis.py").read_text(encoding="utf-8"))
    lists = {t.id: [e.value for e in n.value.elts] for n in ast.walk(tree) if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name) and t.id in ("FIRM_X", "STATE_X")}
    return lists["FIRM_X"] + lists["STATE_X"]


def analyse():
    known_answer_tests()
    controls = headline_controls()
    assert len(controls) == 21 and sorted(controls) == sorted(BLOCK_OF), "BLOCK_OF must cover the headline controls"
    assert {BLOCK_OF[v] for v in controls} == CURRENT_Z - {"Ind"}

    maint = edges_of(MAINTAINED)
    threat = {k: edges_of(rows) for k, (_, rows) in THREATS.items()}
    full = maint.union(*threat.values())
    assert {v for e in full | edges_of(ABSENT) for v in e} == set(NODES)
    assert is_acyclic(NODES, full)
    assert not edges_of(ABSENT) & full, "an edge assumed absent is drawn"
    assert "Mix" in forbidden(maint, TREAT, OUT)

    _, minimal, verdict = classify(maint)
    rec = {b for b, v in verdict.items() if v in ("required", "allowed: precision")
           or (v == "allowed: neutral" and b in CURRENT_Z)}
    res = {"controls": controls, "rec": rec, "minimal": minimal, "verdict": verdict, "variants": {}, "flips": []}

    graphs = [("maintained", maint)] + [(f"without {k}", maint | threat[k]) for k in THREATS] + [("all threats", full)]
    for name, g in graphs:
        valid, mins, ver = classify(g)
        res["variants"][name] = {"n_valid": len(valid), "minimal": mins, "verdict": ver,
                                 "current": adjust_ok(g, CURRENT_Z, CURRENT_R),
                                 "recommended": adjust_ok(g, rec, REC_R),
                                 "recommended + Ypre": adjust_ok(g, rec | {"Ypre"}, REC_R)}

    # what opens if the recommended specification leaves out one of its new parts
    res["leave_out"] = {"Later": adjust_ok(maint, rec, REC_R - {"Later"}),
                        "Rating": adjust_ok(maint, rec - {"Rating"}, REC_R),
                        "OthTax": adjust_ok(maint, rec - {"OthTax"}, REC_R)}

    flips = [("add", a, b, "assumed absent", maint | {(a, b)}) for a, b, _ in ABSENT]
    flips += [("add", a, b, k, maint | {(a, b)}) for k, (_, rows) in THREATS.items() for a, b, _ in rows]
    flips += [("delete", a, b, "maintained", maint - {(a, b)}) for a, b, _ in MAINTAINED if (a, b) != (TREAT, OUT)]
    res["n_flips"] = len(flips)
    for act, a, b, status, g in flips:
        _, _, ver = classify(g)
        changed = {k: (verdict[k], ver[k]) for k in CANDIDATES if ver[k] != verdict[k]}
        rec_ok = adjust_ok(g, rec, REC_R)
        if changed or not rec_ok[0]:
            res["flips"].append((act, a, b, status, changed, rec_ok))

    # alternative: an unobserved regional factor drives both the pre-period economy and the later shocks
    alt = (maint - {("Econ", "GeoShock")}) | {("RegFactor", "Econ"), ("RegFactor", "GeoShock")}
    valid, _, ver = classify(alt)
    res["regional_factor"] = {"n_valid": len(valid), "verdict": ver, "recommended": adjust_ok(alt, rec, REC_R),
                              "without Econ": adjust_ok(alt, rec - {"Econ"}, REC_R)}
    check_statements(res)
    return res


def check_statements(res):
    """Stop if a statement written into roles.csv or graph_check.md no longer follows from the edges."""
    v, var = res["verdict"], res["variants"]
    m = var["maintained"]
    assert {b for b in CANDIDATES if v[b] == "required"} - CURRENT_Z == {"Rating", "OthTax"}
    assert {b for b in CANDIDATES if v[b] == "forbidden"} == {"HPrice", "Ypre"}
    assert {b for b in CANDIDATES if v[b] == "allowed: neutral"} == {"CR90", "Nst"}
    assert m["recommended"][0] and not m["current"][0] and "Later" in m["current"][1]
    assert not m["recommended + Ypre"][0] and "alpha -> Ypre <- eps_pre" in m["recommended + Ypre"][1]
    assert not any(ok for ok, _ in res["leave_out"].values())
    assert all(var[f"without {k}"]["n_valid"] == 0 for k in ("A1", "A2", "A3", "A4", "A5"))
    assert var["without A6"]["verdict"] == v and var["without A6"]["recommended"][0]
    for *_, changed, (ok, _) in res["flips"]:  # a flip either leaves no valid set or keeps the recommended set valid
        assert ok != (set(n for _, n in changed.values()) == {"unidentified"})
    alt = res["regional_factor"]
    assert alt["n_valid"] > 0 and alt["verdict"]["Econ"] == "forbidden" and not alt["recommended"][0]
    assert alt["without Econ"][0]


# ---------- output ----------
def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def edge_rows():
    return ([(a, b, why, "maintained") for a, b, why in MAINTAINED]
            + [(a, b, why, f"threat {k}") for k, (_, rows) in THREATS.items() for a, b, why in rows]
            + [(a, b, why, "assumed absent") for a, b, why in ABSENT])


def role(verdict):
    return "optional" if verdict.startswith("allowed") else verdict


def role_rows(res):
    rows = []
    for b in CANDIDATES:
        plain, why, when, status = ROLE_TEXT[b]
        names = "; ".join(v for v in res["controls"] if BLOCK_OF[v] == b) or NEW_VARIABLES.get(b, "none yet")
        rows.append((b, names, plain, role(res["verdict"][b]), "yes" if b in CURRENT_Z else "no", why, when, status))
    return rows + [LATER_ROW]


def code(reason):
    """'open path: D <- ...' with the path in code style."""
    head, _, tail = reason.partition(": ")
    return f"{head}: `{tail}`"


def summary(res):
    v, var = res["verdict"], res["variants"]
    m = var["maintained"]
    plain = {b: ROLE_TEXT[b][0] for b in CANDIDATES}

    def listed(want):
        return "; ".join(f"{plain[b]} (`{b}`)" for b in CANDIDATES if role(v[b]) == want)

    lost = [f for f in res["flips"] if not f[5][0]]
    moved = [f for f in res["flips"] if f[5][0]]
    lines = [
        "# Which controls does the spread effect need?", "",
        "Written by `scripts/control_graph.py`; do not edit. The verdicts follow from the assumed edges in `edges.csv`, "
        "not from data. `roles.csv` gives the reason, timing and data status of each control. Symbols are defined in "
        "the last table.", "",
        "## Answers", "",
        f"- **Current specification: not valid.** The {len(res['controls'])} controls with industry and cohort "
        f"indicators leave an {code(m['current'][1])}. Unlike control units, treated units are not screened on "
        "footprint in states that adopt later inside the window. The specification also lacks the credit rating and the "
        "tax changes in the firm's other footprint states.",
        "- **Recommended specification: valid under the maintained edges.** Apply the later-adoption rule to both "
        "groups (drop units exposed to another adoption inside their own window; control units already meet it on "
        "their footprint before enactment), keep the current controls, and add the two missing ones.",
        f"  - Required: {listed('required')}.",
        f"  - Optional: {listed('optional')}.",
        f"  - Forbidden: {listed('forbidden')}.",
        f"- **Adding the pre-period spread makes it invalid.** It leaves an {code(m['recommended + Ypre'][1])}. The "
        "pre-period spread depends on both the firm's credit type and the transitory pricing shock, so conditioning on "
        "it links the two.",
        "- **Channel variables are never controls**, because they may carry the effect: "
        + "; ".join(CHANNEL_VARIABLES) + ". Only `Mix` is drawn in this graph; the others are excluded by definition.",
        "",
        "Each new part is needed. Leaving one out of the recommended specification gives:", "",
        "| Left out | Result |", "|---|---|"]
    label = {"Later": "later-adoption rule", "Rating": "credit rating", "OthTax": "other-state tax changes"}
    lines += [f"| {label[k]} (`{k}`) | {code(why)} |" for k, (_, why) in res["leave_out"].items()]
    lines += ["", "## Dropping one assumption", "",
              "Each assumption rules out the edges marked `threat` in `edges.csv`. Dropping it adds all of them.", "",
              "| Dropped | Assumption | Verdicts | Recommended specification |", "|---|---|---|---|"]
    for k, (meaning, _) in THREATS.items():
        x = var[f"without {k}"]
        ok, why = x["recommended"]
        lines.append(f"| {k} | {meaning} | {'no valid set of controls' if x['n_valid'] == 0 else 'unchanged'} | "
                     f"{'valid' if ok else code(why)} |")
    lines += ["", "None of the candidate controls can replace A1 to A5. A6 does not change the verdicts.", "",
              "## Changing one edge", "",
              f"Of {res['n_flips']} single-edge changes, {len(lost)} leave no valid set of controls and {len(moved)} "
              "change the role of some controls while the recommended specification stays valid. The rest change no "
              "role.", "",
              "Changes that leave no valid set:", "",
              "| Added edge | Status in the graph | Recommended specification |", "|---|---|---|"]
    assert all(act == "add" for act, *_ in lost)
    lines += [f"| `{a} -> {b}` | {status if status == 'assumed absent' else 'threat ' + status} | {code(why)} |"
              for _, a, b, status, _, (_, why) in lost]
    lines += ["", "Changes that move a role (\"optional, improves precision\": the control affects the "
              "outcome but not treatment):", "", "| Change | New roles |", "|---|---|"]
    text = {"allowed: precision": "optional, improves precision", "allowed: neutral": "optional",
            "allowed: avoid": "optional, better left out"}
    for act, a, b, _, changed, _ in moved:
        new = {}
        for k, (old, now) in changed.items():
            new.setdefault((text.get(old, old), text.get(now, now)), []).append(f"`{k}`")
        lines.append(f"| {act} `{a} -> {b}` | "
                     + "; ".join(f"{', '.join(ks)}: {old} to {now}" for (old, now), ks in new.items()) + " |")
    alt = res["regional_factor"]
    lines += ["", "## One alternative structure", "",
              "The maintained graph says that the pre-period state economy predicts later regional shocks. If instead "
              "an unobserved regional factor (`RegFactor`) drives both, the economy controls (`Econ`) become forbidden "
              f"and the recommended specification fails: {code(alt['recommended'][1])}. Dropping `Econ` restores a "
              "valid set in that case.", "",
              "## Symbols", "",
              "`A -> B` means that A affects B. In a path, `A -> B <- C` is open only if B, or something B affects, is "
              "conditioned on (by a control or a sample rule); conditioning on any other node of a path closes it. "
              "\"Observed\" means measurable in principle; `roles.csv` says which data are in hand, that is, in the "
              "delivered dataset.", "", "| Symbol | Meaning | Observed |", "|---|---|---|"]
    lines += [f"| `{k}` | {meaning} | {obs} |" for k, (meaning, obs) in NODES.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    res = analyse()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "edges.csv", ["from", "to", "reason", "status"], edge_rows())
    write_csv(OUT_DIR / "roles.csv", ["block", "variables", "plain_name", "role", "in_current_specification", "reason",
                                      "measured", "data_status"], role_rows(res))
    (OUT_DIR / "graph_check.md").write_text(summary(res), encoding="utf-8", newline="\n")
    print(f"current specification valid: {res['variants']['maintained']['current'][0]}; "
          f"recommended specification valid: {res['variants']['maintained']['recommended'][0]}; "
          f"wrote edges.csv, roles.csv and graph_check.md to {OUT_DIR.relative_to(REPO)}")


if __name__ == "__main__":
    main()
