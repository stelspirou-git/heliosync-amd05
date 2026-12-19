# Step 3: 
# Secular rates of every representative orbit (T5_1) and relative drift of all 784 pairs (T5_2).

from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, DAY, INFRA_ALT, CUST_ALT, INCS
from amd05 import secular as S

OUT = Path(__file__).parent / "outputs"
DEG_PER_DAY = np.degrees(1.0) * DAY

# Part 1: 
# rates of every representative orbit (Table T5_1)

rows = []
for role, alts in [("infrastructure" , INFRA_ALT) , ("customer" , CUST_ALT)]:
    for h in alts:
        for inc in INCS:
            Od, wd, Md, ud = S.rates(RE + h, inc)
            rows.append(dict(role=role, alt_km=h, inc_deg=inc,
                             node_rate_deg_day=Od * DEG_PER_DAY,
                             u_rate_deg_day=ud * DEG_PER_DAY,
                             nodal_period_min=2 * np.pi / ud / 60,
                             frozen_e=S.frozen_e(RE + h, inc) if role == "infrastructure" else np.nan)) 
rates = pd.DataFrame(rows)
rates.round(5).to_csv(OUT / "T5_1_secular_rates.csv", index=False)
print(f"T5_1: {len(rates)} orbits written")

# Part 2: 
# every infrastructure-customer pair (Table T5_2)

rows = []
for hI in INFRA_ALT:
    for iI in INCS:
        for hC in CUST_ALT:
            for iC in INCS:
                aI, aC = RE + hI, RE + hC
                rows.append(dict(infra_alt_km=hI, infra_inc_deg=iI, cust_alt_km=hC, cust_inc_deg=iC,
                                 rel_node_rate_deg_day=(S.node_rate(aI, iI) - S.node_rate(aC, iC)) * DEG_PER_DAY,
                                 T_syn_days=float(S.synodic_period(aI, iI, aC, iC)) / DAY,
                                 T_ph_hours=float(S.phasing_period(aI, iI, aC, iC)) / 3600,
                                 plane_angle_constant=(iI in (0, 180)) or (iC in (0, 180))))
pairs = pd.DataFrame(rows)
pairs.round(4).to_csv(OUT / "T5_2_pairwise_drift.csv", index=False)
print(f"T5_2: {len(pairs)} pairs written")

# Summary for section 5.2

var = pairs[~pairs.plane_angle_constant] # pairs whose plane angle changes with time
rate = var.rel_node_rate_deg_day.abs()

print(f"\nPairs with a changing plane angle: {len(var)} of {len(pairs)}")
print(f"|relative node rate|: median {rate.median():.3f}, max {rate.max():.3f} deg/day")
print(f"T_syn: min {var.T_syn_days.min():.1f} d, median {var.T_syn_days.median():.1f} d")
for label, limit in [("1 year", 365.25), ("5 years", 5 * 365.25)]:
    print(f"  share realigning within {label}: {(var.T_syn_days < limit).mean():.1%}")
print(f"  share taking more than 15 years: {(var.T_syn_days > 15 * 365.25).mean():.1%}")
print(f"T_ph over all pairs: min {pairs.T_ph_hours.min():.1f} h, median {pairs.T_ph_hours.median():.1f} h, "
      f"max {pairs.T_ph_hours.max():.1f} h")

ex = pairs[(pairs.infra_alt_km == 1000) & (pairs.infra_inc_deg == 45) &
           (pairs.cust_alt_km == 400) & (pairs.cust_inc_deg == 45)].iloc[0]
print(f"\nExample 1,000 km/45 deg vs 400 km/45 deg: {ex.rel_node_rate_deg_day:.3f} deg/day, "
      f"T_syn {ex.T_syn_days:.1f} d, T_ph {ex.T_ph_hours:.2f} h")
print("Plane angle of that pair after 0, 61.5, 123, 246 days (deg):",
      np.round(np.degrees(S.plane_angle(45, 45, np.radians(ex.rel_node_rate_deg_day * np.array([0, 61.5, 123.06, 246.12])))), 1))

# Run in terminal:
# Result:
# T5_1: 56 orbits written
# T5_2: 784 pairs written

# Pairs with a changing plane angle: 400 of 784
# relative node rate|: median 2.712, max 10.149 deg/day
# T_syn: min 35.5 d, median 132.7 d
# share realigning within 1 year: 80.0%
# share realigning within 5 years: 93.2%
# share taking more than 15 years: 4.8%
# T_ph over all pairs: min 4.8 h, median 11.1 h, max 111.1 h

# Example 1,000 km/45 deg vs 400 km/45 deg: 1.463 deg/day, T_syn 246.1 d, T_ph 12.87 h
# Plane angle of that pair after 0, 61.5, 123, 246 days (deg): [ 0. 60. 90.  0.]