# Step 13: 
# mitigation - rate matching (T5_9), injection-correction dv (T5_10) and the station-keeping dv budget (T5_11).
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, MU, DAY, CD, INFRA_ALT, CUST_ALT, INCS, INJ, LIFETIMES_YR
from amd05 import secular as S, atmosphere as atm, drag as D

OUT = Path(__file__).parent / "outputs"

# Part 1: rate matching (Table T5_9)
rows = []
for hI in INFRA_ALT:
    for hC in CUST_ALT:
        limit = ((RE + hC) / (RE + hI)) ** 3.5                         # match possible only if |cos iC| <= limit
        i_cut = np.degrees(np.arccos(limit)) if limit <= 1 else np.nan  # nan: infrastructure lower, any iC works
        row = dict(infra_alt_km=hI, cust_alt_km=hC, matchable_from_deg=i_cut, matchable_to_deg=180 - i_cut)
        for iC in INCS:
            row[f"iI_for_iC_{iC}"] = float(S.rate_match_inclination(RE + hI, RE + hC, iC))
        rows.append(row)
rm = pd.DataFrame(rows)
rm.round(2).to_csv(OUT / "T5_9_rate_matching.csv", index=False)
print("T5_9: customer inclinations that can be rate-matched (deg)")
print(rm[["infra_alt_km", "cust_alt_km", "matchable_from_deg", "matchable_to_deg"]].round(1).to_string(index=False))

# Part 2: dv to correct the injection errors (Table T5_10)
rows = []
for h in INFRA_ALT:
    for inc in [53, 90, 98]:
        a = RE + h
        v = np.sqrt(MU / a) * 1e3                                       # circular speed, m/s
        Od = S.node_rate(a, inc)
        for case in ["launcher", "trimmed"]:
            s = INJ[case]
            dv_a = v * s["da"] / (2 * a)                                # semi-major axis: two small burns
            dv_i = 2 * v * np.sin(np.radians(s["di"]) / 2)              # inclination: plane change
            dv_O = v * np.sin(np.radians(inc)) * np.radians(s["dO"])    # node: direct plane change
            dOd_dh = abs(-3.5 * Od / a)                                  # change in node rate per km of altitude
            for dh in [2.0, 10.0]:                                      # node via drift: go dh km off, wait, come back
                t_corr = np.radians(s["dO"]) / (dOd_dh * dh) if dOd_dh > 0 else np.inf
                rows.append(dict(alt_km=h, inc_deg=inc, case=case, item=f"node via drift, dh={dh:g} km",
                                 dv_m_s=v * dh / a, days=t_corr / DAY))
            rows += [dict(alt_km=h, inc_deg=inc, case=case, item="semi-major axis trim", dv_m_s=dv_a, days=0),
                     dict(alt_km=h, inc_deg=inc, case=case, item="inclination trim", dv_m_s=dv_i, days=0),
                     dict(alt_km=h, inc_deg=inc, case=case, item="node, direct plane change", dv_m_s=dv_O, days=0)]
corr = pd.DataFrame(rows)
corr.round(3).to_csv(OUT / "T5_10_injection_correction_dv.csv", index=False)
print("\nT5_10: correction dv at 53 deg (m/s)")
print(corr[corr.inc_deg == 53].pivot_table(index=["case", "item"], columns="alt_km", values="dv_m_s").round(2))
print("\nTime to correct the node by drifting, 53 deg (days)")
print(corr[(corr.inc_deg == 53) & corr.item.str.startswith("node via")].pivot_table(
    index=["case", "item"], columns="alt_km", values="days").round(1))

# Part 3: station-keeping budget, 53 deg, after trim (Table T5_11)
rows = []
for h in INFRA_ALT:
    for sc in ["min", "max"]:
        tab = atm.load_rho_table(OUT / "rho_tables.csv", sc, 53)
        dv_drag = float(D.dv_drag_per_year(h, tab, CD * 0.01))          # A/m 0.01
        c = corr[(corr.alt_km == h) & (corr.inc_deg == 53) & (corr.case == "trimmed")].set_index("item").dv_m_s
        one_off = c["semi-major axis trim"] + c["inclination trim"] + \
            min(c["node, direct plane change"], c["node via drift, dh=10 km"])   # cheaper node option
        for L in LIFETIMES_YR:
            rows.append(dict(alt_km=h, scenario=sc, lifetime_yr=L, drag_dv=dv_drag * L,
                             injection_correction_dv=one_off, total_dv=dv_drag * L + one_off,
                             dv_per_year=(dv_drag * L + one_off) / L))
bud = pd.DataFrame(rows)
bud.round(3).to_csv(OUT / "T5_11_station_keeping_budget.csv", index=False)
print("\nT5_11: total dv per satellite (m/s) over 5, 10 and 15 years")
print(bud.pivot_table(index=["alt_km", "scenario"], columns="lifetime_yr", values="total_dv").round(2))

# Result:
'''T5_9: customer inclinations that can be rate-matched (deg)
 infra_alt_km  cust_alt_km  matchable_from_deg  matchable_to_deg
          500          200                31.2             148.8
          500          400                18.2             161.8
          500          600                 NaN               NaN
          500          900                 NaN               NaN
         1000          200                48.0             132.0
         1000          400                42.0             138.0
         1000          600                34.6             145.4
         1000          900                17.6             162.4
         1500          200                57.9             122.1
         1500          400                53.8             126.2
         1500          600                49.2             130.8
         1500          900                40.7             139.3
         2000          200                64.6             115.4
         2000          400                61.6             118.4
         2000          600                58.2             121.8
         2000          900                52.3             127.7

T5_10: correction dv at 53 deg (m/s)
alt_km                               500    1000   1500   2000
case     item                                                 
launcher inclination trim           13.29  12.83  12.41  12.04
         node via drift, dh=10 km   11.07   9.96   9.03   8.23
         node via drift, dh=2 km     2.21   1.99   1.81   1.65
         node, direct plane change  15.92  15.37  14.87  14.42
         semi-major axis trim        5.53   4.98   4.51   4.12
trimmed  inclination trim            1.33   1.28   1.24   1.20
         node via drift, dh=10 km   11.07   9.96   9.03   8.23
         node via drift, dh=2 km     2.21   1.99   1.81   1.65
         node, direct plane change  15.92  15.37  14.87  14.42
         semi-major axis trim        0.55   0.50   0.45   0.41

Time to correct the node by drifting, 53 deg (days)
alt_km                             500   1000  1500  2000
case     item                                            
launcher node via drift, dh=10 km   6.4   8.8  11.8  15.6
         node via drift, dh=2 km   32.0  43.9  59.0  77.8
trimmed  node via drift, dh=10 km   6.4   8.8  11.8  15.6
         node via drift, dh=2 km   32.0  43.9  59.0  77.8

T5_11: total dv per satellite (m/s) over 5, 10 and 15 years
lifetime_yr          5       10      15
alt_km scenario                        
500    max       141.66  270.37  399.07
       min        22.49   32.03   41.58
1000   max        12.31   12.87   13.44
       min        11.85   11.96   12.07
1500   max        10.74   10.76   10.78
       min        10.74   10.75   10.76
2000   max         9.85    9.85    9.85
       min         9.85    9.85    9.85'''
