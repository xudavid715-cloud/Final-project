"""Headline figure: test MAE with 95% block-bootstrap intervals. Run after evaluate.py."""
import matplotlib.pyplot as plt
import pandas as pd

ci = pd.read_csv("results/bootstrap_ci.csv", index_col=0)
m = pd.read_csv("results/test_metrics.csv", index_col=0)
rows = ["Last week", "Forest", "Poisson"]
labels = {"Last week": "Weekly rule\n(repeat last week)", "Forest": "Random forest", "Poisson": "Poisson regression"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
for i, r in enumerate(rows):
    lo, hi, obs = ci.loc[r, "0.025"], ci.loc[r, "0.975"], ci.loc[r, "Observed"]
    color = "#087C78" if r == "Last week" else "#7A8794"
    ax.plot([lo, hi], [i, i], color=color, lw=6, alpha=.35, solid_capstyle="round")
    ax.plot(obs, i, "o", color=color, ms=9)
    ax.plot(m.loc[r, "CV MAE"], i, "D", color="#B65618", ms=6, mfc="white", mew=1.8)
    ax.text(hi + 1, i, f"{obs:.1f}  [{lo:.1f}, {hi:.1f}]", va="center", fontsize=9)
ax.set_yticks(range(3), [labels[r] for r in rows]); ax.set_ylim(3.0, -0.5)
ax.set_xlim(45, 100); ax.set_xlabel("Mean absolute error, rentals per hour (lower is better)")
ax.set_title("Test MAE, Oct–Dec 2012, with 95% interval", loc="left", fontsize=10.5)
ax.plot([], [], "D", color="#B65618", mfc="white", label="Cross-validation mean (4 quarters)")
ax.legend(loc="lower right", fontsize=8, frameon=False)
g = ci.loc["Gain over last week"]
bx.axvline(0, color="#263349", lw=1)
bx.plot([g["0.025"], g["0.975"]], [0, 0], color="#087C78", lw=6, alpha=.35, solid_capstyle="round")
bx.plot(g["Observed"], 0, "o", color="#087C78", ms=9)
bx.text(g["Observed"], 0.2, f"{g['Observed']:+.1f}  [{g['0.025']:+.1f}, {g['0.975']:+.1f}]", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
bx.set_ylim(-0.6, 0.5); bx.set_yticks([]); bx.set_xlim(-12, 14)
bx.set_xlabel("Rentals per hour saved by the forest")
bx.set_title("Forest's gain over the weekly rule", loc="left", fontsize=10.5)
for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False)
bx.spines["left"].set_visible(False)
fig.tight_layout()
fig.savefig("figures/headline_mae.png", dpi=200)
print("saved figures/headline_mae.png")
