# Step 7: 
# Figure 2 - drag decay from each start altitude (a) and drag make-up dv (b).
from pathlib import Path
import numpy as np
import matplotlib as mpl
from amd05.constants import RE, YEAR, CD, FLOOR_ALT
from amd05 import atmosphere as atm
from amd05 import drag as D
from amd05.plotting import figure_style, panel_letter

OUT = Path(__file__).parent / "outputs"
tabs = {sc: atm.load_rho_table(OUT / "rho_tables.csv", sc, 53) for sc in ["min", "max"]}
plt = figure_style()
colours = {"max": "#B4462B", "min": "#2F6DB5"}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.1, 2.9), gridspec_kw=dict(wspace=0.42))

# Panel a: mean altitude against time, A/m 0.01
for sc, ls in [("max", "-"), ("min", "--")]:
    for h0 in [600, 700, 800, 1000]:
        sol, _ = D.decay(h0, tabs[sc], CD * 0.01, max_yr=15)
        t = np.linspace(0, min(15 * YEAR, sol.t[-1]), 400)
        a1.plot(t / YEAR, sol.sol(t)[0] - RE, ls=ls, color=colours[sc], lw=1.3)
a1.axhline(FLOOR_ALT, color="#6B6B6B", lw=0.8, ls=":")
a1.text(14.8, FLOOR_ALT - 8, "500 km floor", ha="right", va="top", fontsize=7, color="#6B6B6B")
for h0 in [600, 700, 800, 1000]:
    a1.text(0.2, h0 + 8, f"{h0:,} km start", fontsize=7, va="bottom", color="#333333")
a1.plot([], [], color=colours["max"], ls="-", label="Cycle 25 maximum")      # legend entries only
a1.plot([], [], color=colours["min"], ls="--", label="Cycle 25 minimum")
a1.legend(loc="center right", bbox_to_anchor=(1.0, 0.8), fontsize=7)
a1.set_xlim(0, 15); a1.set_ylim(400, 1060); a1.set_xticks([0, 5, 10, 15])
a1.set_xlabel("Years from 1 Jan 2027"); a1.set_ylabel("Mean altitude (km)")
a1.set_title("600 km falls below the floor")
panel_letter(a1, "a")

# Panel b: make-up dv per year, band = A/m 0.005-0.02, line = 0.01
hh = np.linspace(500, 1000, 101)
for sc in ["max", "min"]:
    lo = [D.dv_drag_per_year(h, tabs[sc], CD * 0.005) for h in hh]
    mid = [D.dv_drag_per_year(h, tabs[sc], CD * 0.01) for h in hh]
    hi = [D.dv_drag_per_year(h, tabs[sc], CD * 0.02) for h in hh]
    a2.fill_between(hh, lo, hi, color=colours[sc], alpha=0.18, lw=0)
    a2.plot(hh, mid, color=colours[sc], ls="-" if sc == "max" else "--", lw=1.3,
            label=f'Cycle 25 {"maximum" if sc == "max" else "minimum"}')
a2.set_yscale("log"); a2.set_xlim(500, 1000)
a2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))   # 0.1, 1, 10 instead of 10^-1 ...
a2.set_xlabel("Infrastructure altitude (km)"); a2.set_ylabel("Drag make-up Δv (m/s per year)")
a2.set_title("Make-up Δv falls with altitude")
a2.legend(loc="upper right", fontsize=7)
panel_letter(a2, "b")

fig.savefig(OUT / "Fig5_2_drag_decay.png")
plt.close(fig)
print("Saved outputs/Fig5_2_drag_decay.png")

