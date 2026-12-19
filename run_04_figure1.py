# Step 4: 
# Figure 1 - secular node drift (a) and plane realignment periods (b).
from pathlib import Path
import numpy as np
import matplotlib as mpl
from matplotlib.colors import LogNorm
from amd05.constants import RE, DAY, INFRA_ALT, CUST_ALT, INCS
from amd05 import secular as S
from amd05.plotting import figure_style, panel_letter

OUT = Path(__file__).parent / "outputs"
DEG_PER_DAY = np.degrees(1.0) * DAY
plt = figure_style()

#  Data for panel b: 
# T_syn for 1,000 km infrastructure vs 400 km customer
M = np.full((7, 7), np.nan)              # T_syn in days; NaN = no drift
lab = np.empty((7, 7), dtype=object)     # text written in each cell
for r, iI in enumerate(INCS):            # rows: infrastructure inclination
    for c, iC in enumerate(INCS):        # columns: customer inclination
        if iI in (0, 180) or iC in (0, 180):
            lab[r, c] = "–"              # equatorial: plane angle never changes
            continue
        d = abs(S.node_rate(RE + 1000, iI) - S.node_rate(RE + 400, iC)) * DEG_PER_DAY
        if d < 1e-6:
            lab[r, c] = "∞"              # equal node rates (both polar): never drift
            continue
        M[r, c] = 360 / d
        lab[r, c] = f"{M[r, c]:.0f}" if M[r, c] < 1000 else f"{M[r, c] / 365.25:.1f} y"
n_drift = int(np.sum(~np.isnan(M)))
n_year = int(np.sum(M < 365.25))
print(f"Panel b: {n_year} of {n_drift} drifting pairs realign within a year")

# Figure: 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.1, 3.0), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.55))

# Panel a: 
# node rate vs inclination for every representative altitude
inc = np.linspace(0, 180, 361)
blues, oranges = mpl.colormaps["Blues"], mpl.colormaps["Oranges"]
for k, h in enumerate(CUST_ALT):
    ax1.plot(inc, S.node_rate(RE + h, inc) * DEG_PER_DAY, ls="--", lw=1.1, color=blues(0.45 + 0.15 * k), label=f"{h} km")
for k, h in enumerate(INFRA_ALT):
    ax1.plot(inc, S.node_rate(RE + h, inc) * DEG_PER_DAY, ls="-", lw=1.4, color=oranges(0.45 + 0.15 * k), label=f"{h:,} km")
ax1.axhline(0, color="#6B6B6B", lw=0.6)
ax1.axhline(0.9856, color="#6B6B6B", lw=0.6, ls=":")
ax1.text(178, 1.3, "SSO rate", fontsize=7, color="#6B6B6B", ha="right")
ax1.set_xlim(0, 180); ax1.set_xticks([0, 45, 90, 135, 180])
ax1.set_xlabel("Inclination (deg)"); ax1.set_ylabel("Node drift rate (deg/day)")
ax1.set_title("Low, less inclined orbits drift fastest")
handles, labels = ax1.get_legend_handles_labels()
leg1 = ax1.legend(handles[:4], labels[:4], title="Customer", loc="upper left", bbox_to_anchor=(0.0, 0.93),
                  fontsize=7, title_fontsize=7, handlelength=1.6, borderaxespad=0.2)
ax1.add_artist(leg1)                     # keep the first legend when adding the second
ax1.legend(handles[4:], labels[4:], title="Infrastructure", loc="lower right",
           fontsize=7, title_fontsize=7, handlelength=1.6, borderaxespad=0.2)
panel_letter(ax1, "a")

# Panel b: 
# heat map of T_syn, log colour scale
norm = LogNorm(vmin=30, vmax=3000)
im = ax2.imshow(M, cmap="viridis", norm=norm, aspect="auto")
ax2.imshow(np.where(np.isnan(M), 1.0, np.nan), cmap=mpl.colors.ListedColormap(["#E6E6E6"]), aspect="auto")  # grey for no-drift cells
for r in range(7):
    for c in range(7):
        v = M[r, c]
        colour = "white" if (not np.isnan(v) and norm(v) < 0.55) else "black"   # readable on dark and light cells
        ax2.text(c, r, lab[r, c], ha="center", va="center", fontsize=7, color=colour)
ax2.set_xticks(range(7)); ax2.set_xticklabels(INCS)
ax2.set_yticks(range(7)); ax2.set_yticklabels(INCS)
ax2.set_xlabel("Customer inclination, 400 km (deg)")
ax2.set_ylabel("Infrastructure inclination,\n1,000 km (deg)")
ax2.set_title(f"{n_year} of {n_drift} drifting pairs realign within a year")
for s in ax2.spines.values():
    s.set_visible(False)
ax2.tick_params(length=0)
cb = fig.colorbar(im, ax=ax2, fraction=0.05, pad=0.03)
cb.set_label("Realignment period T$_{syn}$ (days)")
cb.set_ticks([30, 100, 300, 1000, 3000]); cb.set_ticklabels(["30", "100", "300", "1k", "3k"])
panel_letter(ax2, "b")

fig.savefig(OUT / "Fig5_1_secular_drift.png")
plt.close(fig)
print("Saved outputs/Fig5_1_secular_drift.png")
