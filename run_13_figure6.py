"""Step 13: Figure 6 - rate-matching inclination at 1,000 km (a) and the matchable band (b)."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
from amd05.constants import RE, CUST_ALT
from amd05 import secular as S
from amd05.plotting import figure_style, panel_letter

OUT = Path(__file__).parent / "outputs"
plt = figure_style()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.1, 2.9), gridspec_kw=dict(wspace=0.45))

# Panel a: matching infrastructure inclination at 1,000 km against customer inclination
iC = np.linspace(0, 180, 721)
for k, hC in enumerate(CUST_ALT):
    a1.plot(iC, S.rate_match_inclination(RE + 1000, RE + hC, iC), color=mpl.colormaps["Blues"](0.45 + 0.15 * k),
            lw=1.4, label=f"{hC} km")                 # NaN where no match: matplotlib leaves a gap
a1.plot([0, 180], [0, 180], color="#6B6B6B", lw=0.6, ls=":")      # same inclination, for reference
a1.set_xlim(0, 180); a1.set_ylim(0, 180)
a1.set_xticks([0, 45, 90, 135, 180]); a1.set_yticks([0, 45, 90, 135, 180])
a1.set_xlabel("Customer inclination (deg)"); a1.set_ylabel("Matching infrastructure\ninclination at 1,000 km (deg)")
a1.set_title("Low inclinations cannot be matched")
a1.legend(title="Customer altitude", fontsize=7, title_fontsize=7, loc="upper left")

# Panel b: band of customer inclinations that can be matched, against infrastructure altitude
hI = np.linspace(500, 2000, 301)
for hC, colour in [(200, "#2F6DB5"), (900, "#C77C02")]:
    ratio = ((RE + hC) / (RE + hI)) ** 3.5
    cut = np.where(ratio >= 1, 0.0, np.degrees(np.arccos(np.clip(ratio, -1, 1))))
    a2.fill_between(hI, cut, 180 - cut, color=colour, alpha=0.18, lw=0)
    a2.plot(hI, cut, color=colour, lw=1.3, label=f"{hC} km customer")
    a2.plot(hI, 180 - cut, color=colour, lw=1.3)
a2.set_xlim(500, 2000); a2.set_ylim(0, 180); a2.set_yticks([0, 45, 90, 135, 180])
a2.set_xlabel("Infrastructure altitude (km)"); a2.set_ylabel("Matchable customer\ninclination (deg)")
a2.set_title("The band narrows with height")
a2.legend(fontsize=7, loc="center right")

panel_letter(a1, "a"); panel_letter(a2, "b")
fig.savefig(OUT / "Fig5_6_rate_matching.png")
plt.close(fig)
print("Saved outputs/Fig5_6_rate_matching.png")


