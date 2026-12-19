# Step 10: 
# Figure 3 - 99th-percentile node (a) and phase (b) errors from injection errors, 53 deg.
from pathlib import Path
import pandas as pd
import matplotlib as mpl
from matplotlib.lines import Line2D
from amd05.plotting import figure_style, panel_letter

OUT = Path(__file__).parent / "outputs"
mc = pd.read_csv(OUT / "T5_6_injection_mc.csv")
plt = figure_style()
ALTS = [500, 1000, 1500, 2000]
colour = {h: mpl.colormaps["viridis"](k / 3 * 0.85) for k, h in enumerate(ALTS)}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.1, 2.9), gridspec_kw=dict(wspace=0.42))
for case, ls, marker in [("launcher", "-", "o"), ("trimmed", "--", "s")]:
    for h in ALTS:
        d = mc[(mc.infra_alt_km == h) & (mc.inc_deg == 53) & (mc.case == case)].sort_values("t_days")
        a1.plot(d.t_days / 365.25, d.node_err_p99_deg, ls=ls, marker=marker, ms=3, color=colour[h], lw=1.2)
        a2.plot(d.t_days / 365.25, d.phase_err_p99_deg, ls=ls, marker=marker, ms=3, color=colour[h], lw=1.2)
for ax in (a1, a2):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([30 / 365.25, 1, 5, 15]); ax.set_xticklabels(["30 d", "1", "5", "15"])
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Years from 1 Jan 2027")
a1.set_ylabel("99th-percentile node error (deg)")
a2.set_ylabel("99th-percentile phase error (deg)")
a1.set_title("Trimming cuts node drift tenfold")
a2.set_title("Phase drifts by laps unless controlled")
a2.axhline(360, color="#6B6B6B", lw=0.7, ls=":")
a2.text(14, 300, "one full lap", fontsize=7, color="#6B6B6B", ha="right", va="top")
alt_handles = [Line2D([], [], color=colour[h], lw=1.4, label=f"{h:,} km") for h in ALTS]
case_handles = [Line2D([], [], color="#444444", ls="-", marker="o", ms=3, label="Launcher dispersion"),
                Line2D([], [], color="#444444", ls="--", marker="s", ms=3, label="After orbit trim")]
a1.legend(handles=alt_handles, loc="upper left", fontsize=7)
a2.legend(handles=case_handles, loc="lower right", fontsize=7)
panel_letter(a1, "a"); panel_letter(a2, "b")
fig.savefig(OUT / "Fig5_3_injection_mc.png")
plt.close(fig)
print("Saved outputs/Fig5_3_injection_mc.png")


