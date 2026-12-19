# Step 14c: 
# station-keeping phase box - how far each satellite may wander from its slot (T5_18).
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, DAY, CD, DB_FRAC, BUFFER_S
from amd05 import coverage as CV, atmosphere as atm, drag as D

OUT = Path(__file__).parent / "outputs"
cust = CV.customer_set(6)


def phase_box_test(name, box_deg, seeds=(0, 1, 2), days=(0, 365, 3652, 5479)):
    """Offset every satellite's phase by a random amount within +-box_deg (same a and i, so the offsets
    stay fixed) and return the worst availability and longest gap over 3 seeds and 4 dates."""
    worst, longest_gap = 1.0, 0.0
    for s in seeds:
        c, _ = CV.reference_constellation(name, OUT / "rc_sizes.json")
        rng = np.random.default_rng(500 + s)
        c["u0"] = c["u0"] + np.radians(rng.uniform(-box_deg, box_deg, len(c["a"])))
        c = CV.with_rates(c)
        for day in days:
            avail, longest = CV.window_stats(c, cust, day * DAY)
            worst = min(worst, avail.min()); longest_gap = max(longest_gap, longest.max())
    return worst, longest_gap


t0 = time.time()
rows = []
for name in ["RC-1", "RC-2"]:
    for box in [0.5, 1, 2, 5, 10]:
        worst, gap = phase_box_test(name, box)
        rows.append(dict(constellation=name, phase_box_deg=box, worst_availability=worst, longest_gap_s=gap,
                         meets=(worst >= 0.995 and gap <= BUFFER_S)))
        print(f"  {name} +-{box:>4} deg: worst availability {worst:.4f}, longest gap {gap:.0f} s "
              f"({time.time() - t0:.0f} s)", flush=True)
pb = pd.DataFrame(rows)
pb.to_csv(OUT / "T5_18_phase_box_tolerance.csv", index=False)
print("\nSaved T5_18")

print("\nPhase error that differential drag builds up between 30-day make-up burns, 1,000 km:")
for sc in ["min", "max"]:
    tab = atm.load_rho_table(OUT / "rho_tables.csv", sc, 53)
    s30 = abs(float(D.diff_drag_separation(1000, tab, CD * 0.01, DB_FRAC, 30 * DAY)))
    print(f"  solar {sc}: {np.degrees(s30 / (RE + 1000)):.3f} deg")

# Results:
'''RC-1 +- 0.5 deg: worst availability 1.0000, longest gap 0 s (17 s)
  RC-1 +-   1 deg: worst availability 1.0000, longest gap 0 s (37 s)
  RC-1 +-   2 deg: worst availability 1.0000, longest gap 0 s (55 s)
  RC-1 +-   5 deg: worst availability 0.9997, longest gap 30 s (76 s)
  RC-1 +-  10 deg: worst availability 0.9972, longest gap 150 s (96 s)
  RC-2 +- 0.5 deg: worst availability 1.0000, longest gap 0 s (122 s)
  RC-2 +-   1 deg: worst availability 1.0000, longest gap 0 s (145 s)
  RC-2 +-   2 deg: worst availability 1.0000, longest gap 0 s (170 s)
  RC-2 +-   5 deg: worst availability 0.9997, longest gap 30 s (195 s)
  RC-2 +-  10 deg: worst availability 0.9969, longest gap 180 s (216 s)

Saved T5_18

Phase error that differential drag builds up between 30-day make-up burns, 1,000 km:
  solar min: 0.005 deg
  solar max: 0.028 deg'''
