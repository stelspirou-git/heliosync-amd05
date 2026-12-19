# Step 6: 
# Orbit-averaged density tables for every altitude, inclination and solar scenario.

import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05 import atmosphere as atm

OUT = Path(__file__).parent / "outputs"
alts = np.arange(100, 1001, 25)       # 100-1,000 km every 25 km
incs = [0, 45, 53, 60, 75, 82, 90]    # density depends on |sin i|: 0-90 deg covers every orbit

t0 = time.time()
rows = []
for sc in ["min", "max"]:
    for inc in incs:
        for h in alts:
            rho = atm.orbit_avg_density(h, inc, sc, nsamp=20000, seed=int(h) + inc)
            rows.append(dict(scenario=sc, inc_deg=inc, alt_km=h, rho_kg_m3=rho))
    print(f"  solar {sc} done ({time.time() - t0:.0f} s)")
rho_df = pd.DataFrame(rows)
rho_df.to_csv(OUT / "rho_tables.csv", index=False)
print(f"Saved outputs/rho_tables.csv: {len(rho_df)} rows")

# Look at the table
pv = rho_df.pivot_table(index="alt_km", columns=["scenario", "inc_deg"], values="rho_kg_m3")
print("\nDensity (kg/m^3) at 53 deg:")
print(pv.loc[[200, 400, 500, 700, 1000], [("min", 53), ("max", 53)]].map(lambda v: f"{v:.2e}"))

by_alt = rho_df[rho_df.alt_km.between(400, 1000)].groupby(["scenario", "alt_km"]).rho_kg_m3
print(f"\nLargest spread across inclinations, 400-1,000 km: {(by_alt.max() / by_alt.min() - 1).max():.1%}")

# The interpolation object used by the drag code
tab = atm.load_rho_table(OUT / "rho_tables.csv", "max", 53)
print("\nRhoTable, solar max, 53 deg:")
print(f"  density at 512.5 km (between table rows): {float(tab(512.5)):.3e} kg/m^3")
print(f"  scale height at 500 km: {float(tab.scale_height(500)):.1f} km, at 1,000 km: {float(tab.scale_height(990)):.1f} km")
print(f"  density at 1,500 km (extrapolated): {float(tab(1500)):.2e} kg/m^3")

# Result: 
'''   solar min done (191 s)
  solar max done (338 s)
Saved outputs/rho_tables.csv: 518 rows

Density (kg/m^3) at 53 deg:
scenario       min       max
inc_deg         53        53
alt_km                      
200       1.81e-10  3.24e-10
400       7.56e-13  5.81e-12
500       9.49e-14  1.28e-12
700       5.99e-15  9.36e-14
1000      1.18e-15  6.02e-15

Largest spread across inclinations, 400-1,000 km: 18.8%

RhoTable, solar max, 53 deg:
  density at 512.5 km (between table rows): 1.072e-12 kg/m^3
  scale height at 500 km: 69.4 km, at 1,000 km: 151.2 km
  density at 1,500 km (extrapolated): 2.21e-16 kg/m^3
  '''
