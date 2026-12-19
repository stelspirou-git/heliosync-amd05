# Step 12: 
# Figure 5 - worst-customer availability of RC-1 (a) and RC-2 (b) over 15 years.
import json
from pathlib import Path
import pandas as pd
from amd05.plotting import figure_style, panel_letter

OUT = Path(__file__).parent / "outputs"
L2 = pd.read_csv(OUT / "T5_12_constellation_coverage.csv")
sizes = json.loads((OUT / "rc_sizes.json").read_text())
plt = figure_style()
colours = {"nominal": "#1F4E79", "trimmed": "#C77C02", "launcher": "#9E3D3D"}
labels = {"nominal": "Perfect placement", "trimmed": "After orbit trim, uncorrected",
          "launcher": "Launcher dispersion, uncorrected"}

fig, axs = plt.subplots(1, 2, figsize=(6.1, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, name in zip(axs, ["RC-1", "RC-2"]):
    for case, ls in [("launcher", ":"), ("trimmed", "--"), ("nominal", "-")]:
        d = L2[(L2.constellation == name) & (L2.case == case)]
        for r, g in d.groupby("realisation"):
            ax.plot(g.day / 365.25, 100 * g.min_avail, ls=ls, color=colours[case],
                    lw=1.6 if case == "nominal" else 0.9, alpha=1 if case == "nominal" else 0.8,
                    label=labels[case] if r == 0 else None)          # one legend entry per case
    ax.axhline(99.5, color="#6B6B6B", lw=0.7, ls="-.")
    ax.set_xlim(0, 15); ax.set_xticks([0, 5, 10, 15]); ax.set_ylim(30, 102)
    ax.set_xlabel("Years from 1 Jan 2027")
c1, c2 = sizes["RC-1"], sizes["RC-2"]
axs[0].set_ylabel("Worst-customer availability (%)")
axs[0].set_title(f"RC-1, Walker star 90°:{c1['T']}/{c1['P']}/{c1['F']}")
axs[1].set_title(f"RC-2, Walker delta 53°:{c2['T']}/{c2['P']}/{c2['F']}")
axs[0].text(14.8, 97.5, "99.5% target", ha="right", va="top", fontsize=7, color="#6B6B6B")
axs[1].legend(loc="lower right", fontsize=7)
panel_letter(axs[0], "a"); panel_letter(axs[1], "b", dx=-0.06)
fig.savefig(OUT / "Fig5_5_constellation_coverage.png")
plt.close(fig)
print("Saved outputs/Fig5_5_constellation_coverage.png")

