# Step 9, part 2: 
# one infrastructure satellite and one customer.
# (a) visibility against plane angle (T5_7); (b) visibility over 15 years for every pair (T5_8).
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, DAY, INFRA_ALT, CUST_ALT, INCS, BUFFER_S
from amd05 import secular as S
from amd05 import geometry as G

OUT = Path(__file__).parent / "outputs"


def positions(t, aI, aC, theta, phI, phC, nI, nC):
    """Positions of the two satellites at times t. The customer orbits in the x-y plane; the
    infrastructure plane is tilted by the plane angle theta about the x-axis (their line of nodes)."""
    uC = nC * t + phC
    uI = nI * t + phI
    rC = np.stack([aC * np.cos(uC), aC * np.sin(uC), np.zeros_like(uC)], -1)
    rI = np.stack([aI * np.cos(uI), aI * np.cos(theta) * np.sin(uI), aI * np.sin(theta) * np.sin(uI)], -1)
    return rI, rC


def refine_edges(t_lo, t_hi, vis_at, vis_after, iters=5):
    """Bisection between two samples that bracket a change of visibility: halves the interval
    `iters` times, so a 30 s bracket becomes ~1 s. Works on many edges at once."""
    lo, hi = t_lo.copy(), t_hi.copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        right_half = (vis_at(mid) == vis_after)           # the change happens before mid
        hi = np.where(right_half, mid, hi)
        lo = np.where(right_half, lo, mid)
    return 0.5 * (lo + hi)


def visibility_stats(hI, hC, theta_deg, days=20, dt=30.0, n_phase=3, seed=0):
    """Share of time in view and gap statistics for one altitude pair at a fixed plane angle,
    averaged over n_phase random starting phases."""
    aI, aC = RE + hI, RE + hC
    th = np.radians(theta_deg)
    nI, nC = S.mean_motion(aI), S.mean_motion(aC)
    rng = np.random.default_rng(seed)
    t = np.arange(0, days * DAY, dt)
    fractions, gap_list = [], []
    for _ in range(n_phase):
        phI, phC = rng.uniform(0, 2 * np.pi, 2)
        vis = G.los(*positions(t, aI, aC, th, phI, phC, nI, nC))
        fractions.append(vis.mean())
        _, s, e = G.gaps(vis, dt)
        inner = (s > 0) & (e < len(t))                     # keep only gaps fully inside the window
        s, e = s[inner], e[inner]
        if len(s):
            def vis_at(tq, phI=phI, phC=phC):
                return G.los(*positions(tq, aI, aC, th, phI, phC, nI, nC))
            t_start = refine_edges(t[s - 1], t[s], vis_at, False)    # link lost
            t_end = refine_edges(t[e - 1], t[e], vis_at, True)       # link back
            gap_list.append(t_end - t_start)
    g = np.concatenate(gap_list) if gap_list else np.array([])
    return dict(vis_frac=float(np.mean(fractions)),
                max_gap_min=float(g.max() / 60) if len(g) else 0.0,
                mean_gap_min=float(g.mean() / 60) if len(g) else 0.0,
                n_gaps=int(len(g)),
                frac_gaps_over_buffer=float(np.mean(g > BUFFER_S)) if len(g) else 0.0)


# (a) visibility map against plane angle (Table T5_7)
t0 = time.time()
rows = []
for hI in INFRA_ALT:
    for hC in CUST_ALT:
        for th in np.arange(0, 181, 5):
            st = visibility_stats(hI, hC, th, seed=int(hI + hC + th))
            st.update(infra_alt_km=hI, cust_alt_km=hC, theta_deg=th)
            rows.append(st)
vmap = pd.DataFrame(rows)
vmap.to_csv(OUT / "T5_7_pairwise_visibility_map.csv", index=False)
print(f"T5_7: {len(vmap)} cases ({time.time() - t0:.0f} s)")
sel = (vmap.infra_alt_km == 1000) & vmap.theta_deg.isin([0, 30, 60, 90, 120, 150, 180])
print("\nShare of time in view, 1,000 km infrastructure (rows: plane angle, columns: customer altitude):")
print(vmap[sel].pivot_table(index="theta_deg", columns="cust_alt_km", values="vis_frac").round(3))
print("\nLongest gap (min), 1,000 km infrastructure:")
print(vmap[sel].pivot_table(index="theta_deg", columns="cust_alt_km", values="max_gap_min").round(1))
print(f"\nWhole map: in view {vmap.vis_frac.min():.1%}-{vmap.vis_frac.max():.1%}; longest gap "
      f"{vmap.max_gap_min.max() / 60:.1f} h; share of gaps longer than 3 min at least {vmap.frac_gaps_over_buffer.min():.1%}")

# (b) the plane angle drifts: visibility over 15 years, every pair (Table T5_8)
days = np.arange(0, 15 * 365.25 + 1, 1.0)                 # daily for 15 years
start_dO = np.radians(np.arange(0, 360, 30))              # 12 starting node differences
rows = []
for hI in INFRA_ALT:
    for iI in INCS:
        for hC in CUST_ALT:
            curve = vmap[(vmap.infra_alt_km == hI) & (vmap.cust_alt_km == hC)].sort_values("theta_deg")
            for iC in INCS:
                dO_per_day = (S.node_rate(RE + hI, iI) - S.node_rate(RE + hC, iC)) * DAY
                for k, d0 in enumerate(start_dO):
                    theta = np.degrees(S.plane_angle(iI, iC, d0 + dO_per_day * days))
                    vis = np.interp(theta, curve.theta_deg.values, curve.vis_frac.values)   # from map (a)
                    yearly = vis[:int(15 * 365)].reshape(15, 365).mean(axis=1)
                    rows.append(dict(infra_alt_km=hI, infra_inc_deg=iI, cust_alt_km=hC, cust_inc_deg=iC,
                                     dO0_deg=k * 30, vis_mean_15yr=vis.mean(),
                                     vis_min_yearly=yearly.min(), vis_max_yearly=yearly.max(),
                                     vis_min_daily=vis.min(), vis_max_daily=vis.max(),
                                     theta_min=theta.min(), theta_max=theta.max()))
                    if (hI, iI, hC, iC) == (1000, 45, 400, 45) and k in (0, 6):          # example for Figure 4c
                        np.save(OUT / f"pair_example_dO{k * 30}.npy", np.vstack([days, vis, theta]))
life = pd.DataFrame(rows)
life.round(4).to_csv(OUT / "T5_8_pairwise_visibility_lifetime.csv", index=False)
swing = life.vis_max_daily - life.vis_min_daily
print(f"\nT5_8: {len(life):,} cases (784 pairs x 12 starting node differences)")
print(f"15-year mean visibility: min {life.vis_mean_15yr.min():.3f}, median {life.vis_mean_15yr.median():.3f}, "
      f"max {life.vis_mean_15yr.max():.3f}")
print(f"Share of cases whose daily visibility swings by more than 10 points: {(swing > 0.1).mean():.0%}")
ex = life[(life.infra_alt_km == 1000) & (life.infra_inc_deg == 45) & (life.cust_alt_km == 400) & (life.cust_inc_deg == 45)]
print(f"Example 1,000 km/45 deg vs 400 km/45 deg: in view {ex.vis_min_daily.min():.1%}-{ex.vis_max_daily.max():.1%}, "
      f"plane angle {ex.theta_min.min():.0f}-{ex.theta_max.max():.0f} deg")

# Result: 
'''T5_7: 592 cases (45 s)

Share of time in view, 1,000 km infrastructure (rows: plane angle, columns: customer altitude):
cust_alt_km    200    400    600    900
theta_deg                              
0            0.214  0.254  0.274  0.280
30           0.181  0.229  0.252  0.239
60           0.086  0.126  0.148  0.142
90           0.074  0.104  0.122  0.121
120          0.087  0.125  0.148  0.143
150          0.182  0.230  0.253  0.246
180          0.214  0.254  0.274  0.268

Longest gap (min), 1,000 km infrastructure:
cust_alt_km    200    400    600     900
theta_deg                               
0            439.6  578.0  875.2  3718.4
30           458.5  608.1  922.1  3730.1
60           466.2  621.0  891.0  3580.7
90           468.1  533.7  796.1  3168.2
120          376.5  388.3  499.5  2077.6
150           41.4   39.7   39.3    41.0
180           37.8   36.7   36.6    38.1

Whole map: in view 4.3%-28.0%; longest gap 62.7 h; share of gaps longer than 3 min at least 94.4%

T5_8: 9,408 cases (784 pairs x 12 starting node differences)
15-year mean visibility: min 0.043, median 0.138, max 0.280
Share of cases whose daily visibility swings by more than 10 points: 43%
Example 1,000 km/45 deg vs 400 km/45 deg: in view 10.4%-25.4%, plane angle 0-90 deg'''
