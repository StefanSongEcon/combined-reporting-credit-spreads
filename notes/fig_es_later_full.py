"""Event study figure for the reply memo: all treated vs later-adoption-excluded sample (90% CIs)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
d = pd.read_csv(H.parent / "results/es_later_full/event_study.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for s, lab, off, c in [("all_treated", "All treated units", -0.1, "#7f7f7f"),
                       ("excluded", "Excluding treated units exposed to later adoptions", 0.1, "#1f4e79")]:
    x = d[d["sample"] == s]
    ax.errorbar(x.k + off, x.theta, yerr=1.645 * x.se, fmt="o", ms=4, capsize=2.5, lw=1.1, color=c, label=lab)
ax.plot([-1], [0], "ks", ms=4)
ax.axhline(0, color="grey", lw=0.7); ax.axvline(-0.5, color="grey", ls=":", lw=0.7)
ax.set_xticks(range(-5, 5)); ax.set_xlabel("Years relative to enactment")
ax.set_ylabel("Effect on log spread")
ax.legend(frameon=False, fontsize=8, loc="upper left")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(H / "fig_es_later_full.pdf")
