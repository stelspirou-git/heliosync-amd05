# Step 10: 
# injection-error Monte Carlo (T5_6) and its cross-checks.
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, DAY, YEAR, CD, INJ
from amd05 import secular as S, montecarlo as MC, atmosphere as atm

OUT = Path(__file__).parent / "outputs"
T_OUT = np.array([30, 365.25, 5 * 365.25, 10 * 365.25, 15 * 365.25])     # output times, days


def run_mc(h, inc, case, N, seed, scenario=None, drag=False):
    """Node and phase errors (deg) of N injected satellites relative to the nominal slot, at T_OUT.
    Without drag: mean altitude is held by make-up burns, so each error drifts at a constant rate."""
    rng = np.random.default_rng(seed)
    da, di, dO = MC.sample_injection(case, N, rng)
    a0 = RE + h
    if not drag:
        Od0, _, _, ud0 = S.rates(a0, inc)                  # nominal rates
        Od1, _, _, ud1 = S.rates(a0 + da, inc + di)        # rates of each injected satellite
        t = T_OUT[:, None] * DAY                           # (times, 1) x (N,) -> (times, N)
        return np.degrees(np.radians(dO) + (Od1 - Od0) * t), np.degrees((ud1 - ud0) * t)
    tab = atm.load_rho_table(OUT / "rho_tables.csv", scenario, inc)
    B = CD * 0.01
    nom = MC.propagate_mean(np.array([a0]), inc, np.array([0.0]), np.array([0.0]), T_OUT, rho_fn=tab, B=B, dt_days=2.0)
    per = MC.propagate_mean(a0 + da, inc + di, np.radians(dO), np.zeros(N), T_OUT, rho_fn=tab, B=B, dt_days=2.0)
    return np.degrees(per["O"] - nom["O"]), np.degrees(per["u"] - nom["u"])


# Monte Carlo with sample size doubled until the 15-year 99th percentile settles
t0 = time.time()
rows, final_N, cases = [], [], []
for h in [500, 1000, 1500, 2000]:
    for inc in [53, 90, 98]:
        for case in ["launcher", "trimmed"]:
            N, prev = 1000, None
            while True:
                dO_err, du_err = run_mc(h, inc, case, N, seed=h + inc + N)
                p99 = np.percentile(np.abs(dO_err[-1]), 99)
                if prev is not None and abs(p99 / prev - 1) < 0.01:      # changed by < 1%: converged
                    break
                if N >= 64000:                                           # cap
                    break
                prev, N = p99, N * 2
            final_N.append(N); cases.append((h, inc, case))
            for k, td in enumerate(T_OUT):
                rows.append(dict(infra_alt_km=h, inc_deg=inc, case=case, N=N, t_days=td,
                                 node_err_p99_deg=np.percentile(np.abs(dO_err[k]), 99),
                                 phase_err_p99_deg=np.percentile(np.abs(du_err[k]), 99)))
mc = pd.DataFrame(rows)
mc.to_csv(OUT / "T5_6_injection_mc.csv", index=False)
print(f"T5_6: {len(cases)} cases ({time.time() - t0:.0f} s); final sample sizes {dict(sorted(pd.Series(final_N).value_counts().items()))}")

print("\n99th-percentile node error after 15 years (deg):")
print(mc[mc.t_days == T_OUT[-1]].pivot_table(index=["case", "infra_alt_km"], columns="inc_deg",
                                              values="node_err_p99_deg").round(2))
print("\n99th-percentile phase error at 53 deg (deg), after 30 days and 1 year:")
print(mc[(mc.inc_deg == 53) & (mc.t_days < 400)].pivot_table(index=["case", "infra_alt_km"], columns="t_days",
                                                              values="phase_err_p99_deg").round(1))

# Cross-checks
print("\nCross-check 1: linear screen vs Monte Carlo, 1,000 km, 53 deg, launcher, 15 years")
a0, i0, s = RE + 1000, 53, INJ["launcher"]
Od = S.node_rate(a0, i0)
c_a = -3.5 * Od / a0                                    # d(Omega_dot)/da
c_i = -Od * np.tan(np.radians(i0)) * np.pi / 180        # d(Omega_dot)/di, per degree
sigma15 = np.hypot(np.radians(s["dO"] / 3), np.hypot(c_a * s["da"] / 3, c_i * s["di"] / 3) * 15 * YEAR)
mc_val = mc[(mc.infra_alt_km == 1000) & (mc.inc_deg == 53) & (mc.case == "launcher") & (mc.t_days == T_OUT[-1])].node_err_p99_deg.iloc[0]
print(f"  linear 99th percentile {np.degrees(2.576 * sigma15):.2f} deg; Monte Carlo {mc_val:.2f} deg")

print("\nCross-check 2: does letting the altitude decay (no make-up burns) change the result? Solar max, trimmed")
for h in [700, 1000]:
    held, _ = run_mc(h, 53, "trimmed", 4000, seed=7)
    decayed, _ = run_mc(h, 53, "trimmed", 4000, seed=7, scenario="max", drag=True)
    print(f"  {h:5d} km: 15-year node error {np.percentile(abs(held[-1]), 99):.3f} deg held, "
          f"{np.nanpercentile(abs(decayed[-1]), 99):.3f} deg with decay")

print("\nCross-check 3: cases that hit the 64,000 cap, re-run with other seeds")
for (h, inc, case), N in zip(cases, final_N):
    if N >= 64000:
        p = [np.percentile(np.abs(run_mc(h, inc, case, n, seed=sd)[0][-1]), 99) for n, sd in [(64000, 1), (64000, 2), (128000, 3)]]
        print(f"  {h} km {inc} deg {case}: 15-year p99 = {np.round(p, 3)} (64k, 64k, 128k)")

print("\nCross-check 4: phase drift per km of semi-major-axis error")
for h in [500, 1000, 2000]:
    a_ = RE + h
    rate = np.degrees(1.5 * S.mean_motion(a_) / a_ * DAY)             # deg/day per km
    print(f"  {h:5d} km: {rate:.3f} deg/day per km; staying within 1 deg/yr needs |da| < {1 / 365.25 / rate * 1000:.1f} m")

# Results:
'''T5_6: 24 cases (1 s); final sample sizes {2000: 7, 4000: 4, 8000: 4, 16000: 3, 32000: 4, 64000: 2}

99th-percentile node error after 15 years (deg):
inc_deg                    53     90     98
case     infra_alt_km                      
launcher 500           125.66  61.65  66.79
         1000           88.59  48.32  51.36
         1500           67.19  40.27  41.24
         2000           51.85  30.78  32.98
trimmed  500            12.56   6.18   6.67
         1000            8.85   4.87   5.14
         1500            6.72   4.07   4.13
         2000            5.17   3.08   3.31

99th-percentile phase error at 53 deg (deg), after 30 days and 1 year:
t_days                 30.00   365.25
case     infra_alt_km                
launcher 500            327.4  3985.8
         1000           255.5  3110.8
         1500           219.1  2667.5
         2000           186.3  2267.7
trimmed  500             31.0   377.5
         1000            25.5   311.0
         1500            21.9   266.7
         2000            18.2   221.3

Cross-check 1: linear screen vs Monte Carlo, 1,000 km, 53 deg, launcher, 15 years
  linear 99th percentile 89.45 deg; Monte Carlo 88.59 deg

Cross-check 2: does letting the altitude decay (no make-up burns) change the result? Solar max, trimmed
    700 km: 15-year node error 10.564 deg held, 15.687 deg with decay
   1000 km: 15-year node error 8.840 deg held, 8.935 deg with decay

Cross-check 3: cases that hit the 64,000 cap, re-run with other seeds
  1500 km 53 deg launcher: 15-year p99 = [67.72  67.827 67.566] (64k, 64k, 128k)
  1500 km 53 deg trimmed: 15-year p99 = [6.772 6.771 6.766] (64k, 64k, 128k)

Cross-check 4: phase drift per km of semi-major-axis error
    500 km: 1.195 deg/day per km; staying within 1 deg/yr needs |da| < 2.3 m
   1000 km: 1.003 deg/day per km; staying within 1 deg/yr needs |da| < 2.7 m
   2000 km: 0.730 deg/day per km; staying within 1 deg/yr needs |da| < 3.8 m'''
    