# Step 7: 
# drag decay over 15 years, time to the 500 km floor, make-up dv (T5_3),
# differential drag (T5_4) and the size of every perturbation (T5_5).
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import (RE, MU, DAY, YEAR, CD, CR, J2, P_SRP, MU_SUN, MU_MOON, AU, DB_FRAC, FLOOR_ALT)
from amd05 import atmosphere as atm
from amd05 import drag as D

OUT = Path(__file__).parent / "outputs"
RHO = OUT / "rho_tables.csv"
tabs = {sc: atm.load_rho_table(RHO, sc, 53) for sc in ["min", "max"]}    # 53 deg density, both scenarios

# Part 1: decay from each start altitude (Table T5_3)
rows = []
for sc in ["min", "max"]:
    for am in [0.005, 0.01, 0.02]:                       # area-to-mass ratio, m^2/kg (A5)
        B = CD * am
        for h0 in [500, 600, 700, 800, 900, 1000]:
            sol, t_reentry = D.decay(h0, tabs[sc], B, max_yr=15)           # 15 years or re-entry at 150 km
            t_floor = np.nan
            if h0 > FLOOR_ALT:
                _, t_floor = D.decay(h0, tabs[sc], B, floor=FLOOR_ALT, max_yr=15)

            def alt_at(years):                            # altitude after `years`, NaN if already re-entered
                t = years * YEAR
                return float(sol.sol(t)[0] - RE) if t <= sol.t[-1] else np.nan

            dv = float(D.dv_drag_per_year(h0, tabs[sc], B))
            rows.append(dict(scenario=sc, area_to_mass=am, B=B, start_alt_km=h0,
                             alt_5yr=alt_at(5), alt_10yr=alt_at(10), alt_15yr=alt_at(15),
                             years_to_500km=(0.0 if h0 <= FLOOR_ALT else t_floor / YEAR),
                             reentry_years=(t_reentry / YEAR if np.isfinite(t_reentry) else np.nan),
                             dv_hold_m_s_per_yr=dv, dv_15yr_m_s=dv * 15))
life = pd.DataFrame(rows)
life.round(4).to_csv(OUT / "T5_3_drag_lifetime_dv.csv", index=False)

cols = ["scenario", "start_alt_km", "alt_15yr", "years_to_500km", "reentry_years", "dv_hold_m_s_per_yr"]
print("T5_3 at A/m 0.01:")
print(life[life.area_to_mass == 0.01][cols].round(2).to_string(index=False))
fl = life[(life.start_alt_km > FLOOR_ALT) & life.years_to_500km.notna()]
print("\nCases that reach the 500 km floor within 15 years:")
print(fl[["scenario", "area_to_mass", "start_alt_km", "years_to_500km"]].round({"years_to_500km": 2}).to_string(index=False))

# Part 2: differential drag, 10% ballistic-coefficient spread, A/m 0.01 (Table T5_4)
rows = []
for sc in ["min", "max"]:
    for h in [500, 600, 700, 800, 1000]:
        for label, t in [("30 d", 30 * DAY), ("1 yr", YEAR)]:
            s = abs(float(D.diff_drag_separation(h, tabs[sc], CD * 0.01, DB_FRAC, t)))
            rows.append(dict(scenario=sc, alt_km=h, horizon=label, along_track_km=s, phase_deg=np.degrees(s / (RE + h))))
dd = pd.DataFrame(rows)
dd.round(3).to_csv(OUT / "T5_4_differential_drag.csv", index=False)
print("\nT5_4: phase drift between two satellites with a 10% ballistic-coefficient difference (deg):")
print(dd.pivot_table(index=["scenario", "alt_km"], columns="horizon", values="phase_deg").round(2))

# Part 3: size of each perturbing acceleration, m/s^2 (Table T5_5)
D_MOON = 384400.0                                       # km
rows = []
for h in [500, 1000, 1500, 2000]:
    r_km = RE + h; r = r_km * 1e3; v = np.sqrt(MU / r_km) * 1e3          # m, m/s
    a_J2 = 1.5 * J2 * MU * 1e9 * (RE * 1e3) ** 2 / r ** 4                # J2 term, its largest size
    a_drag = 0.5 * float(tabs["max"](h)) * (CD * 0.02) * v ** 2          # drag, solar max, A/m 0.02 (worst case)
    a_srp = P_SRP * CR * 0.02                                            # radiation pressure, A/m 0.02
    a_sun = 2 * MU_SUN * 1e9 * r / (AU * 1e3) ** 3                        # Sun tidal term
    a_moon = 2 * MU_MOON * 1e9 * r / (D_MOON * 1e3) ** 3                  # Moon tidal term
    rows.append(dict(alt_km=h, J2=a_J2, drag_max=a_drag, SRP=a_srp, sun=a_sun, moon=a_moon,
                     SRP_over_J2=a_srp / a_J2, sun_over_J2=a_sun / a_J2, moon_over_J2=a_moon / a_J2,
                     SRP_over_drag=a_srp / a_drag))
om = pd.DataFrame(rows)
om.to_csv(OUT / "T5_5_perturbation_magnitudes.csv", index=False)
print("\nT5_5: perturbing accelerations (m/s^2) and ratios:")
print(om.map(lambda x: f"{x:.2e}" if isinstance(x, float) else x).to_string(index=False))

# Result:
'''T5_3 at A/m 0.01:
scenario  start_alt_km  alt_15yr  years_to_500km  reentry_years  dv_hold_m_s_per_yr
     min           500       NaN            0.00          14.07                1.91
     min           600    589.26             NaN            NaN                0.36
     min           700    696.64             NaN            NaN                0.12
     min           800    798.31             NaN            NaN                0.06
     min           900    898.98             NaN            NaN                0.03
     min          1000    999.34             NaN            NaN                0.02
     max           500       NaN            0.00           1.39               25.74
     max           600       NaN            4.62           6.01                6.49
     max           700    619.24             NaN            NaN                1.83
     max           800    781.02             NaN            NaN                0.60
     max           900    892.94             NaN            NaN                0.23
     max          1000    996.56             NaN            NaN                0.11

Cases that reach the 500 km floor within 15 years:
scenario  area_to_mass  start_alt_km  years_to_500km
     max         0.005           600            9.24
     max         0.010           600            4.62
     max         0.020           600            2.31
     max         0.020           700           10.72

T5_4: phase drift between two satellites with a 10% ballistic-coefficient difference (deg):
horizon             1 yr  30 d
scenario alt_km               
max      500     1015.04  6.85
         600      252.17  1.70
         700       70.09  0.47
         800       22.61  0.15
         1000       4.15  0.03
min      500       75.25  0.51
         600       13.97  0.09
         700        4.49  0.03
         800        2.20  0.01
         1000       0.81  0.01

T5_5: perturbing accelerations (m/s^2) and ratios:
 alt_km       J2 drag_max      SRP      sun     moon SRP_over_J2 sun_over_J2 moon_over_J2 SRP_over_drag
    500 1.18e-02 1.63e-06 1.19e-07 5.45e-07 1.19e-06    1.01e-05    4.63e-05     1.01e-04      7.27e-02
   1000 8.89e-03 7.16e-09 1.19e-07 5.85e-07 1.27e-06    1.33e-05    6.58e-05     1.43e-04      1.66e+01
   1500 6.84e-03 2.46e-10 1.19e-07 6.25e-07 1.36e-06    1.73e-05    9.14e-05     1.99e-04      4.82e+02
   2000 5.34e-03 8.47e-12 1.19e-07 6.64e-07 1.45e-06    2.22e-05    1.24e-04     2.71e-04      1.40e+04'''
