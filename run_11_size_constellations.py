# Step 11: 
# size the reference constellations RC-1 (polar Walker star) and RC-2 (53 deg Walker delta).
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import RE, DAY, CUST_ALT, INCS
from amd05 import secular as S, coverage as CV

OUT = Path(__file__).parent / "outputs"
A_RC = RE + 1000.0                       # both constellations at 1,000 km
T_ORBIT = 2 * np.pi / S.mean_motion(A_RC)


def frozen_geometry(sats):
    """Keplerian motion only (no node drift) for the one-orbit sizing check."""
    s = dict(sats)
    s["Od"] = np.zeros_like(s["a"])
    s["ud"] = S.mean_motion(s["a"])
    return s


def covers_all(T, P, F, inc, star, pts, t):
    """True if every grid point has at least one satellite in view at every time."""
    const = frozen_geometry(CV.walker(T, P, F, inc, A_RC, star=star))
    return CV.point_coverage(const, pts, t).all()


# Three test grids on the 200 km shell (the hardest customer altitude), over one orbital period
r200 = RE + 200.0
grids = [("coarse", CV.grid_points(300, r200), np.arange(0, T_ORBIT, 120.0)),
         ("fine", CV.grid_points(1500, r200), np.arange(0, T_ORBIT, 30.0)),
         ("verification", CV.grid_points(8000, r200), np.arange(0, T_ORBIT, 10.0))]


def size(inc, star, T_min=6, T_max=200):
    """Smallest Walker pattern (by T, then P, then F) that passes all three grids."""
    tried = 0
    for T in range(T_min, T_max + 1):
        print(f"    T = {T} ...", end="\r", flush=True)
        for P in [p for p in range(2, T) if T % p == 0 and T // p >= 2]:     # P divides T, >= 2 per plane
            for F in range(P):
                tried += 1
                passed = True
                for name, pts, t in grids:                                    # cheap grid first
                    if not covers_all(T, P, F, inc, star, pts, t):
                        if name == "verification":
                            print(f"    {T}/{P}/{F} passed the coarse and fine grids but leaves holes on the 8,000-point grid")
                        passed = False
                        break
                if passed:
                    return dict(T=T, P=P, F=F, tried=tried)
    return None


t0 = time.time()
print("RC-1: polar (90 deg) Walker star")
rc1 = size(90, True)
print(f"RC-1 = {rc1['T']}/{rc1['P']}/{rc1['F']} after {rc1['tried']} patterns ({time.time() - t0:.0f} s)")
t0 = time.time()
print("\nRC-2: 53 deg Walker delta")
rc2 = size(53, False)
print(f"RC-2 = {rc2['T']}/{rc2['P']}/{rc2['F']} after {rc2['tried']} patterns ({time.time() - t0:.0f} s)")
(OUT / "rc_sizes.json").write_text(json.dumps({"RC-1": rc1, "RC-2": rc2}, indent=1))
print("\nSaved outputs/rc_sizes.json")

# First-day check with J2 drift: 28 customer orbits x 12 starting nodes, 30 s steps
cust = CV.customer_set(12)
t_day = np.arange(0, DAY, 30.0)
for name, cfg, inc, star in [("RC-1", rc1, 90, True), ("RC-2", rc2, 53, False)]:
    const = CV.with_rates(CV.walker(cfg["T"], cfg["P"], cfg["F"], inc, A_RC, star=star))
    avail = CV.visible(const, cust, t_day).mean(axis=1)
    print(f"{name}: worst of {len(avail)} customers on day 1: {avail.min():.4f} of the time in view")


    