# Step 14a: 
# control tolerance - how long coverage survives each kind of placement error (T5_14).
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import DAY, BUFFER_S
from amd05 import coverage as CV

OUT = Path(__file__).parent / "outputs"
cust = CV.customer_set(6)                                          # 168 customers
CHECK_DAYS = np.array([5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5479])    # roughly doubling, to 15 years


def first_failure_day(name, da3=0.0, dO3=0.0, di3=0.0, seed=0):
    """Give every satellite a random error of one kind (3-sigma da3 km, dO3 deg, di3 deg) and return the
    first check day on which any customer drops below 99.5% or has a gap longer than 3 min (inf = never)."""
    c, _ = CV.reference_constellation(name, OUT / "rc_sizes.json")
    rng = np.random.default_rng(seed)
    n = len(c["a"])
    c["a"] = c["a"] + rng.normal(0, da3 / 3, n)
    c["O0"] = c["O0"] + np.radians(rng.normal(0, dO3 / 3, n))
    c["i"] = c["i"] + np.radians(rng.normal(0, di3 / 3, n))
    c = CV.with_rates(c)
    for day in CHECK_DAYS:
        avail, longest = CV.window_stats(c, cust, day * DAY)
        if avail.min() < 0.995 or longest.max() > BUFFER_S:
            return day
    return np.inf


t0 = time.time()
rows = []
for name in ["RC-1", "RC-2"]:
    for err, unit, sizes, key in [("semi-major axis", "km", [0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "da3"),
                                  ("node", "deg", [0.01, 0.03, 0.1, 0.15], "dO3"),
                                  ("inclination", "deg", [0.001, 0.003, 0.01], "di3")]:
        for size in sizes:
            for seed in range(2):
                day = first_failure_day(name, seed=seed, **{key: size})
                rows.append(dict(constellation=name, error=err, size_3sigma=size, unit=unit, seed=seed,
                                 first_fail_day=day))
        print(f"  {name} {err} done ({time.time() - t0:.0f} s)", flush=True)
tol = pd.DataFrame(rows)
tol.to_csv(OUT / "T5_14_control_tolerance.csv", index=False)
print("\nT5_14: first day on which coverage fails (inf = never in 15 years), seed 0 / seed 1")
print(tol.pivot_table(index=["constellation", "error", "size_3sigma"], columns="seed", values="first_fail_day").to_string())


