# Step 9, part 2: 
# Figure 4 - single-satellite visibility against plane angle (a, b) and over time (c).
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
from amd05.constants import CUST_ALT, BUFFER_S
from amd05.plotting import figure_style, panel_letter

OUT = Path(__file__).parent / "outputs"
vmap = pd.read_csv(OUT / "T5_7_pairwise_visibility_map.csv")
plt = figure_style()
blues = {h: mpl.colormaps["Blues"](0.45 + 0.15 * k) for k, h in enumerate(CUST_ALT)}

fig = plt.figure(figsize=(6.1, 4.9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85], hspace=0.62, wspace=0.42)
a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[1, :])   # c spans both columns

# Panels a and b: 1,000 km infrastructure, one line per customer altitude
for h in CUST_ALT:
    d = vmap[(vmap.infra_alt_km == 1000) & (vmap.cust_alt_km == h)].sort_values("theta_deg")
    a1.plot(d.theta_deg, 100 * d.vis_frac, color=blues[h], lw=1.3, label=f"{h} km")
    a2.plot(d.theta_deg, d.max_gap_min, color=blues[h], lw=1.3)
a1.set_xlim(0, 180); a1.set_xticks([0, 45, 90, 135, 180]); a1.set_ylim(0, 42)
a1.set_xlabel("Plane angle θ (deg)"); a1.set_ylabel("Time in view (%)")
a1.set_title("One satellite: in view ≤28%")
a1.legend(title="Customer altitude", fontsize=7, title_fontsize=7, loc="upper center", ncol=2, columnspacing=1.0)
a2.set_yscale("log"); a2.set_xlim(0, 180); a2.set_xticks([0, 45, 90, 135, 180])
a2.axhline(BUFFER_S / 60, color="#6B6B6B", lw=0.8, ls=":")
a2.text(5, 3.6, "3 min buffer", fontsize=7, color="#6B6B6B")
a2.set_ylim(1, 8000); a2.set_yticks([1, 10, 100, 1000])
a2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
a2.set_xlabel("Plane angle θ (deg)"); a2.set_ylabel("Longest gap (min)")
a2.set_title("Longest gaps far exceed the buffer")

# Panel c: the example pair over 3 years, two starting node differences
for k, label, ls, colour in [(0, "ΔΩ₀ = 0° (start coplanar)", "-", "#1F4E79"), (180, "ΔΩ₀ = 180°", "--", "#C77C02")]:
    days, vis, theta = np.load(OUT / f"pair_example_dO{k}.npy")
    m = days <= 3 * 365.25
    a3.plot(days[m] / 365.25, 100 * vis[m], ls=ls, color=colour, lw=1.2, label=label)
a3.set_xlim(0, 3); a3.set_ylim(0, 30)
a3.set_xlabel("Years from 1 Jan 2027"); a3.set_ylabel("Time in view (%)")
a3.set_title("Visibility cycles with the 246-day plane realignment")
a3.legend(fontsize=7, loc="lower right", ncol=2)

panel_letter(a1, "a"); panel_letter(a2, "b"); panel_letter(a3, "c", dx=-0.08)
fig.savefig(OUT / "Fig5_4_pairwise_visibility.png")
plt.close(fig)
print("Saved outputs/Fig5_4_pairwise_visibility.png")

