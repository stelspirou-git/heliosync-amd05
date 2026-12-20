# Step 15: 
# independent numerical checks of the semi-analytical coverage model.
# (a) T5_13: RC-1/RC-2 and 28 customers propagated numerically (J2 + J3) vs secular mean-element motion.
# (b) T5_15: relative node rate of three pairs, numerical vs secular formula.
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import MU, RE, DAY, CUST_ALT, INCS
from amd05 import secular as S, propagate as P, coverage as CV, geometry as G

OUT = Path(__file__).parent / "outputs"


def osculating_start(a_mean, i_deg, O_deg, u_deg, iters=4, n_per_orbit=64):
    """Osculating start state whose ORBIT-AVERAGED a and i equal the requested mean values
    (same idea as the frozen-orbit targeting in Step 8)."""
    a0, i0 = a_mean, i_deg
    for _ in range(iters):
        T = 2 * np.pi / S.mean_motion(a_mean)
        t = np.linspace(0, T, n_per_orbit, endpoint=False)
        X = P.propagate(P.coe2rv(a0, 0.0, i0, O_deg, 0.0, u_deg), t, rtol=1e-11, atol=1e-10)
        r = np.linalg.norm(X[:, :3], axis=1)
        v2 = np.sum(X[:, 3:] ** 2, axis=1)
        a_osc = 1 / (2 / r - v2 / MU)                                   # vis-viva
        h = np.cross(X[:, :3], X[:, 3:])
        i_osc = np.degrees(np.arccos(h[:, 2] / np.linalg.norm(h, axis=1)))
        a0 += a_mean - a_osc.mean()                                     # shift by the error in the mean
        i0 += i_deg - i_osc.mean()
    return P.coe2rv(a0, 0.0, i0, O_deg, 0.0, u_deg)


def numerical_positions(sats, t):
    """Propagate every satellite numerically (J2 + J3) from its mean-targeted start: (len(t), n, 3)."""
    X = []
    for k in range(len(sats["a"])):
        s0 = osculating_start(sats["a"][k], np.degrees(sats["i"][k]), np.degrees(sats["O0"][k]), np.degrees(sats["u0"][k]))
        X.append(P.propagate(s0, t, rtol=1e-10, atol=1e-9)[:, :3].copy())   # keep positions only
    return np.stack(X, axis=1)


def any_visible(rI, rC, chunk=2000):
    """(len(t), n_cust): at least one infrastructure satellite in view; in chunks of time to limit memory."""
    out = np.zeros((rI.shape[0], rC.shape[1]), bool)
    for k in range(0, rI.shape[0], chunk):
        out[k:k + chunk] = G.los(rI[k:k + chunk, None, :, :], rC[k:k + chunk, :, None, :]).any(axis=2)
    return out


# (a) 30 days at 30 s: numerical vs semi-analytical (Table T5_13)
t = np.arange(0, 30 * DAY, 30.0)
cust = CV.with_rates(dict(a=np.repeat(RE + np.array(CUST_ALT, float), 7),          # 28 orbits, one each
                          i=np.radians(np.tile(INCS, 4).astype(float)),
                          O0=np.radians(np.arange(28) * 47.0 % 360),                  # spread-out nodes
                          u0=np.radians(np.arange(28) * 29.0 % 360)))                 # and phases
rows = []
CHUNK = 2880                                                          # one day of 30 s steps at a time
for name in ["RC-1", "RC-2"]:
    t0 = time.time()
    c, _ = CV.reference_constellation(name, OUT / "rc_sizes.json")
    c = CV.with_rates(c)
    rI_num, rC_num = numerical_positions(c, t), numerical_positions(cust, t)
    neighbour = np.roll(np.arange(len(c["a"])), 1)                    # each satellite's neighbour in the list
    day1 = worst_pos = worst_spacing = 0.0
    agree = 0
    seen_num = np.zeros(len(cust["a"])); seen_ana = np.zeros(len(cust["a"]))
    for k in range(0, len(t), CHUNK):                                 # compare one day at a time (limits memory)
        tt = t[k:k + CHUNK]
        rI_n, rC_n = rI_num[k:k + CHUNK], rC_num[k:k + CHUNK]
        rI_a, rC_a = CV.positions(c, tt), CV.positions(cust, tt)
        dpos = np.linalg.norm(rI_n - rI_a, axis=2)
        if k == 0:
            day1 = dpos.max()
        worst_pos = max(worst_pos, dpos.max())
        spacing_n = np.linalg.norm(rI_n - rI_n[:, neighbour], axis=2)
        spacing_a = np.linalg.norm(rI_a - rI_a[:, neighbour], axis=2)
        worst_spacing = max(worst_spacing, np.abs(spacing_n - spacing_a).max())
        v_n, v_a = any_visible(rI_n, rC_n), any_visible(rI_a, rC_a)
        agree += int((v_n == v_a).sum())
        seen_num += v_n.sum(axis=0); seen_ana += v_a.sum(axis=0)     # time steps in view, per customer
    rows.append(dict(constellation=name, abs_pos_diff_day1_km=day1, abs_pos_diff_day30_km=worst_pos,
                     pattern_spacing_diff_max_km=worst_spacing,
                     visibility_agreement=agree / (len(t) * len(cust["a"])),
                     avail_num_min=(seen_num / len(t)).min(), avail_ana_min=(seen_ana / len(t)).min()))
    r = rows[-1]
    print(f"{name} ({time.time() - t0:.0f} s): position difference {r['abs_pos_diff_day1_km']:.1f} km after 1 day, "
          f"{r['abs_pos_diff_day30_km']:.1f} km after 30 days; spacing difference {r['pattern_spacing_diff_max_km']:.1f} km; "
          f"visibility agreement {100 * r['visibility_agreement']:.4f}%; worst customer {r['avail_num_min']:.4f} "
          f"(numerical) vs {r['avail_ana_min']:.4f} (semi-analytical)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "T5_13_check_semianalytic_vs_numerical.csv", index=False)

# (b) relative node rate, numerical (J2 only, 60 days) vs secular formula (Table T5_15)
t2 = np.linspace(0, 60 * DAY, 2401)


def node_history(h, inc):
    X = P.propagate(P.coe2rv(RE + h, 0.0, inc, 0.0, 0.0, 0.0), t2, rtol=1e-10, atol=1e-9, j3=False)
    return P.node_from_states(X)


rows = []
for (hI, iI, hC, iC) in [(1000, 45, 400, 45), (1000, 98, 400, 75), (1500, 120, 200, 45)]:
    num = np.degrees(np.polyfit(t2, node_history(hI, iI) - node_history(hC, iC), 1)[0]) * DAY
    ana = np.degrees(S.node_rate(RE + hI, iI) - S.node_rate(RE + hC, iC)) * DAY
    rows.append(dict(pair=f"{hI}/{iI} vs {hC}/{iC}", numerical_deg_day=num, eq_4_13_deg_day=ana,
                     diff_pct=100 * (num / ana - 1)))
chk = pd.DataFrame(rows)
chk.to_csv(OUT / "T5_15_check_relative_node_rate.csv", index=False)
print("\nT5_15: relative node rate (deg/day)")
print(chk.round(4).to_string(index=False))

# Results: 
'''RC-1 (292 s): position difference 29.4 km after 1 day, 119.7 km after 30 days; spacing difference 89.1 km; visibility agreement 100.0000%; worst customer 1.0000 (numerical) vs 1.0000 (semi-analytical)
RC-2 (224 s): position difference 13.2 km after 1 day, 53.6 km after 30 days; spacing difference 31.2 km; visibility agreement 99.9998%; worst customer 0.9999 (numerical) vs 1.0000 (semi-analytical)

T5_15: relative node rate (deg/day)
              pair  numerical_deg_day  eq_4_13_deg_day  diff_pct
 1000/45 vs 400/45             1.4716           1.4627    0.6105
 1000/98 vs 400/75             2.9305           2.9173    0.4528
1500/120 vs 200/45             8.7389           8.7027    0.4154'''

