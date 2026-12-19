# Step 14b: 
# perfect placement, 10% spread in ballistic coefficient, no station-keeping:
# how long until differential drag breaks coverage (T5_16).
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import DAY, CD, DB_FRAC, BUFFER_S
from amd05 import coverage as CV, montecarlo as MC, atmosphere as atm, geometry as G

OUT = Path(__file__).parent / "outputs"
cust = CV.customer_set(6)
STARTS_D = np.arange(0, 15 * 365.25 + 1, 90.0)                    # every 90 days for 15 years


def window_stats_at(const, t0):
    """Like coverage.window_stats, but the constellation's elements are its state at t0 (a snapshot),
    while the customers still drift from the epoch."""
    vis = np.zeros((len(cust["a"]), len(CV.WINDOW)), bool)
    for k in range(0, len(CV.WINDOW), 40):
        tt = CV.WINDOW[k:k + 40]
        rI = CV.positions(const, tt)                  # time measured from the snapshot
        rC = CV.positions(cust, t0 + tt)              # time measured from the epoch
        vis[:, k:k + 40] = G.los(rI[:, None, :, :], rC[:, :, None, :]).any(2).T
    avail = vis.mean(1)
    longest = np.array([(G.gaps(v, 30.0)[0].max() if (~v).any() else 0.0) for v in vis])
    return avail, longest


t0 = time.time()
rows = []
for name in ["RC-1", "RC-2"]:
    base, inc = CV.reference_constellation(name, OUT / "rc_sizes.json")
    n = len(base["a"])
    for sc in ["max", "min"]:
        rng = np.random.default_rng(11)
        B = CD * 0.01 * (1 + DB_FRAC * rng.uniform(-0.5, 0.5, n))   # each satellite: B within +-5% of nominal
        tab = atm.load_rho_table(OUT / "rho_tables.csv", sc, inc)
        # propagate each satellite with drag in mean elements; snapshots every 90 days
        snaps = [MC.propagate_mean(np.array([base["a"][j]]), np.degrees(base["i"][j]), np.array([base["O0"][j]]),
                                   np.array([base["u0"][j]]), STARTS_D, rho_fn=tab, B=B[j], dt_days=2.0)
                 for j in range(n)]
        for k, d0 in enumerate(STARTS_D):
            const = CV.with_rates(dict(a=np.array([s["a"][k][0] for s in snaps]), i=base["i"].copy(),
                                       O0=np.array([s["O"][k][0] for s in snaps]),
                                       u0=np.array([s["u"][k][0] for s in snaps])))
            avail, longest = window_stats_at(const, d0 * DAY)
            phase = [snaps[j]["u"][k][0] - base["u0"][j] for j in range(n)]
            rows.append(dict(constellation=name, scenario=sc, day=d0, min_avail=avail.min(),
                             longest_gap_s=longest.max(), phase_spread_deg=np.degrees(np.ptp(phase))))
        print(f"  {name} solar {sc} done ({time.time() - t0:.0f} s)", flush=True)
dd = pd.DataFrame(rows)
dd.to_csv(OUT / "T5_16_differential_drag_coverage.csv", index=False)
print("\nT5_16: first failure with differential drag only")
for (name, sc), g in dd.groupby(["constellation", "scenario"]):
    bad = g[(g.min_avail < 0.995) | (g.longest_gap_s > BUFFER_S)]
    print(f"  {name} solar {sc}: first failure on day {bad.day.min():.0f}, when the phase spread is "
          f"{bad.phase_spread_deg.iloc[0]:.1f} deg; worst customer over 15 years {g.min_avail.min():.3f}")

# Results:
''' RC-1 semi-major axis done (219 s)
  RC-1 node done (357 s)
  RC-1 inclination done (455 s)
  RC-2 semi-major axis done (627 s)
  RC-2 node done (784 s)
  RC-2 inclination done (887 s)

T5_14: first day on which coverage fails (inf = never in 15 years), seed 0 / seed 1
seed                                            0       1
constellation error           size_3sigma                
RC-1          inclination     0.001           inf     inf
                              0.003           inf     inf
                              0.010           inf     inf
              node            0.010           inf     inf
                              0.030           inf     inf
                              0.100           inf     inf
                              0.150           inf     inf
              semi-major axis 0.003           inf     inf
                              0.010        2560.0  5479.0
                              0.030        1280.0  1280.0
                              0.100         320.0   640.0
                              0.300         160.0   160.0
                              1.000          40.0    80.0
RC-2          inclination     0.001           inf     inf
                              0.003           inf     inf
                              0.010        5479.0     inf
              node            0.010           inf     inf
                              0.030           inf     inf
                              0.100           inf     inf
                              0.150           inf     inf
              semi-major axis 0.003           inf     inf
                              0.010        5479.0  2560.0
                              0.030        1280.0  1280.0
                              0.100         320.0   320.0
                              0.300         160.0    80.0
                              1.000          40.0    40.0
                              
(amd05) PS C:\Users\stels\OneDrive\Attachments\Desktop\AMD05> python run_14b_differential_drag_coverage.py
  RC-1 solar max done (107 s)
  RC-1 solar min done (206 s)
  RC-2 solar max done (329 s)
  RC-2 solar min done (452 s)

T5_16: first failure with differential drag only
  RC-1 solar max: first failure on day 900, when the phase spread is 24.2 deg; worst customer over 15 years 0.682
  RC-1 solar min: first failure on day 1890, when the phase spread is 21.2 deg; worst customer over 15 years 0.687
  RC-2 solar max: first failure on day 990, when the phase spread is 29.2 deg; worst customer over 15 years 0.843
  RC-2 solar min: first failure on day 2160, when the phase spread is 27.1 deg; worst customer over 15 years 0.869'''

    