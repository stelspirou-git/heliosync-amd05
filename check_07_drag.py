# Step 7 check: verification test V4, drag lifetime against the first-order estimate L = H / |da/dt|.
from pathlib import Path
import numpy as np
from amd05.constants import RE, DAY, CD
from amd05 import atmosphere as atm
from amd05 import drag as D

OUT = Path(__file__).parent / "outputs"
tab = atm.load_rho_table(OUT / "rho_tables.csv", "max", 53)     # solar max, 53 deg
B = CD * 0.01                                                    # C_D x A/m = 2.2 x 0.01 m^2/kg

print("Check 1: decay rate at the start (A/m 0.01, solar max)")
for h in [400, 500, 700, 1000]:
    print(f"  {h:5d} km: da/dt = {D.adot(RE + h, tab, B) * DAY * 1000:9.3f} m/day")

print("\nV4: time to fall to 120 km, numerical vs L = H / |da/dt| (criterion: within 20%)")
for h0 in [400, 500]:
    sol, t_hit = D.decay(h0, tab, B, floor=120, max_yr=200)
    H = float(tab.scale_height(h0))
    L = H / abs(D.adot(RE + h0, tab, B))
    ratio = t_hit / L
    print(f"  start {h0} km: numerical {t_hit / DAY:.1f} d, H = {H:.1f} km, H/|da/dt| = {L / DAY:.1f} d, "
          f"ratio {ratio:.3f} ({100 * (ratio - 1):+.1f}%)  -> {'PASS' if abs(ratio - 1) < 0.2 else 'FAIL'}")

# Result: 
'''Check 1: decay rate at the start (A/m 0.01, solar max)
    400 km: da/dt =  -574.497 m/day
    500 km: da/dt =  -127.354 m/day
    700 km: da/dt =    -9.447 m/day
   1000 km: da/dt =    -0.621 m/day

V4: time to fall to 120 km, numerical vs L = H / |da/dt| (criterion: within 20%)
  start 400 km: numerical 98.6 d, H = 62.3 km, H/|da/dt| = 108.4 d, ratio 0.910 (-9.0%)  -> PASS
  start 500 km: numerical 508.9 d, H = 69.4 km, H/|da/dt| = 545.2 d, ratio 0.933 (-6.7%)  -> PASS'''