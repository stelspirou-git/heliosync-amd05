# Step 12: 
# RC-1 and RC-2 availability over 15 years, perfectly placed and with uncorrected injection errors (T5_12). 
# Saves after each run, so an interrupted run carries on where it stopped.
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, DAY
from amd05 import coverage as CV, montecarlo as MC

OUT = Path(__file__).parent / "outputs"
TABLE = OUT / "T5_12_constellation_coverage.csv"
A_RC = RE + 1000.0
sizes = json.loads((OUT / "rc_sizes.json").read_text())
RC = {"RC-1": (sizes["RC-1"], 90, True), "RC-2": (sizes["RC-2"], 53, False)}   # (pattern, inclination, star)
STARTS_D = np.arange(0, 15 * 365.25 + 1, 90.0)          # a one-day window every 90 days: 62 windows
cust = CV.customer_set(6)                               # 28 orbits x 6 starting nodes = 168 customers


def make_constellation(name, case=None, rng=None):
    """Walker pattern at 1,000 km; with `case`, each satellite gets random injection errors (A6, 3-sigma)."""
    cfg, inc, star = RC[name]
    c = CV.walker(cfg["T"], cfg["P"], cfg["F"], inc, A_RC, star=star)
    if case is not None:
        da, di, dO = MC.sample_injection(case, len(c["a"]), rng)
        c["a"] = c["a"] + da
        c["i"] = c["i"] + np.radians(di)
        c["O0"] = c["O0"] + np.radians(dO)
    return CV.with_rates(c)


done = set()
if TABLE.exists():                                       # carry on from an interrupted run
    old = pd.read_csv(TABLE)
    done = set(zip(old.constellation, old.case, old.realisation))
    print(f"Found {len(done)} finished runs in {TABLE.name}; skipping them (delete the file to start again)")

t0 = time.time()
for name in RC:
    for case, n_real in [(None, 1), ("trimmed", 3), ("launcher", 3)]:
        label = case or "nominal"
        for rlz in range(n_real):
            if (name, label, rlz) in done:
                continue
            const = make_constellation(name, case, np.random.default_rng(100 + rlz))
            rows = []
            for d0 in STARTS_D:
                avail, longest = CV.window_stats(const, cust, d0 * DAY)
                rows.append(dict(constellation=name, case=label, realisation=rlz, day=d0,
                                 min_avail=avail.min(), mean_avail=avail.mean(),
                                 share_below_99_5=(avail < 0.995).mean(), longest_gap_s=longest.max()))
            pd.DataFrame(rows).to_csv(TABLE, mode="a", header=not TABLE.exists(), index=False)
            print(f"  {name} {label:8s} realisation {rlz} done ({time.time() - t0:.0f} s)", flush=True)

L2 = pd.read_csv(TABLE)
print(f"\nT5_12: {len(L2)} rows")
for name in RC:
    for label in ["nominal", "trimmed", "launcher"]:
        d = L2[(L2.constellation == name) & (L2.case == label)]
        first_fail = d[d.min_avail < 0.995].day.min()
        print(f"{name} {label:8s}: worst customer {d.min_avail.min():.4f}; mean {d.mean_avail.mean():.4f}; "
              f"first window below 99.5%: day {first_fail:.0f}; longest gap {d.longest_gap_s.max() / 60:.1f} min"
              if np.isfinite(first_fail) else
              f"{name} {label:8s}: worst customer {d.min_avail.min():.4f}; mean {d.mean_avail.mean():.4f}; "
              f"never below 99.5%; longest gap {d.longest_gap_s.max() / 60:.1f} min")

# Result:

''' RC-1 nominal  realisation 0 done (108 s)
  RC-1 trimmed  realisation 0 done (212 s)
  RC-1 trimmed  realisation 1 done (319 s)
  RC-1 trimmed  realisation 2 done (416 s)
  RC-1 launcher realisation 0 done (503 s)
  RC-1 launcher realisation 1 done (598 s)
  RC-1 launcher realisation 2 done (693 s)
  RC-2 nominal  realisation 0 done (821 s)
  RC-2 trimmed  realisation 0 done (944 s)
  RC-2 trimmed  realisation 1 done (1067 s)
  RC-2 trimmed  realisation 2 done (1182 s)
  RC-2 launcher realisation 0 done (1298 s)
  RC-2 launcher realisation 1 done (1405 s)
  RC-2 launcher realisation 2 done (1506 s)

T5_12: 854 rows
RC-1 nominal : worst customer 1.0000; mean 1.0000; never below 99.5%; longest gap 0.0 min
RC-1 trimmed : worst customer 0.3976; mean 0.9304; first window below 99.5%: day 90; longest gap 370.5 min
RC-1 launcher: worst customer 0.4698; mean 0.9366; first window below 99.5%: day 90; longest gap 177.5 min
RC-2 nominal : worst customer 1.0000; mean 1.0000; never below 99.5%; longest gap 0.0 min
RC-2 trimmed : worst customer 0.5531; mean 0.9784; first window below 99.5%: day 90; longest gap 209.0 min
RC-2 launcher: worst customer 0.7264; mean 0.9824; first window below 99.5%: day 90; longest gap 58.0 min'''
        