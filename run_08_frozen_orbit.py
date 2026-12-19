# Step 8: 
# verification test V6, a frozen orbit held for one year (1,000 km, 90 deg, J2 + J3).
import time
from pathlib import Path
import numpy as np
from amd05.constants import MU, RE, DAY
from amd05 import secular as S
from amd05 import propagate as P

OUT = Path(__file__).parent / "outputs"
a, inc = RE + 1000.0, 90.0
e_f = float(S.frozen_e(a, inc))                       # frozen eccentricity, omega = 90 deg
T_orbit = 2 * np.pi / S.mean_motion(a)
N_PER_ORBIT = 48                                      # 48 samples per orbit for the orbit average
t = np.arange(0, 365.25 * DAY, T_orbit / N_PER_ORBIT)
print(f"Frozen eccentricity e_f = {e_f:.6f}; {len(t):,} output times over one year")


def e_vector(X):
# Eccentricity vector in the orbit plane, as (e cos omega, e sin omega), for every row of X.
    r, v = X[:, :3], X[:, 3:]
    rn = np.linalg.norm(r, axis=1)
    vn2 = np.sum(v * v, axis=1)
    ev = ((vn2 - MU / rn)[:, None] * r - np.sum(r * v, axis=1)[:, None] * v) / MU     # eccentricity vector
    h = np.cross(r, v); h = h / np.linalg.norm(h, axis=1)[:, None]                    # orbit normal
    n = np.cross(np.array([0, 0, 1.0]), h); n = n / np.linalg.norm(n, axis=1)[:, None]  # node direction
    return np.sum(ev * n, axis=1), np.sum(ev * np.cross(h, n), axis=1)               # components along node / 90 deg on


def orbit_means(X, times):
# Average the e-vector over each orbit -> mean e, mean omega (deg) and time (days) per orbit.
    ex, ey = e_vector(X)
    m = (len(times) // N_PER_ORBIT) * N_PER_ORBIT                      # whole orbits only
    exm = ex[:m].reshape(-1, N_PER_ORBIT).mean(axis=1)
    eym = ey[:m].reshape(-1, N_PER_ORBIT).mean(axis=1)
    return np.hypot(exm, eym), np.degrees(np.arctan2(eym, exm)), times[:m].reshape(-1, N_PER_ORBIT)[:, 0] / DAY


def state_from_evec(ex, ey):
    """Start state at the ascending node with osculating e-vector (ex, ey)."""
    e = np.hypot(ex, ey); w = np.degrees(np.arctan2(ey, ex))
    return P.coe2rv(a, e, inc, 0, w, -w)


# (a) start with the osculating elements set to the frozen values
t0 = time.time()
X = P.propagate(P.coe2rv(a, e_f, inc, 0, 90.0, -90.0), t, rtol=1e-10, atol=1e-9)
osc_e, osc_w, days = orbit_means(X, t)
print(f"\n(a) osculating start (e = e_f, omega = 90): mean e {osc_e.min():.6f}-{osc_e.max():.6f}, "
      f"omega {osc_w.min():.1f} to {osc_w.max():.1f} deg -> NOT frozen   [{time.time() - t0:.0f} s]")

# (b) an ordinary orbit for comparison
X = P.propagate(P.coe2rv(a, 0.001, inc, 0, 0.0, 0.0), t, rtol=1e-10, atol=1e-9)
nf_e, nf_w, _ = orbit_means(X, t)
print(f"(b) ordinary start (e = 0.001, omega = 0):   mean e {nf_e.min():.6f}-{nf_e.max():.6f}, "
      f"omega {nf_w.min():.0f} to {nf_w.max():.0f} deg -> circulates")

# (c) choose the start so that the ORBIT-AVERAGED e-vector equals (0, e_f)
target = np.array([0.0, e_f])
start = target.copy()
t_short = np.arange(0, 3 * T_orbit, T_orbit / N_PER_ORBIT)          # 3 orbits are enough to measure the mean
print("\n(c) targeting the mean e-vector:")
for it in range(4):
    Xs = P.propagate(state_from_evec(*start), t_short, rtol=1e-11, atol=1e-10)
    ex, ey = e_vector(Xs)
    m = (len(t_short) // N_PER_ORBIT) * N_PER_ORBIT
    mean = np.array([ex[:m].mean(), ey[:m].mean()])
    print(f"    iteration {it}: osculating start {start.round(6)}, orbit mean {mean.round(6)}")
    start = start - (mean - target)                                 # shift the start by the error
X = P.propagate(state_from_evec(*start), t, rtol=1e-10, atol=1e-9)
mean_e, mean_w, _ = orbit_means(X, t)
e_dev = np.max(np.abs(mean_e / e_f - 1)); w_dev = np.max(np.abs(mean_w - 90))
print(f"    one year: mean e {mean_e.min():.6f}-{mean_e.max():.6f} (max {100 * e_dev:.1f}% from e_f), "
      f"omega {mean_w.min():.1f}-{mean_w.max():.1f} (max {w_dev:.2f} deg from 90) -> frozen")

np.savez(OUT / "v6_frozen.npz", t_days=days, osc_e=osc_e, osc_w=osc_w, mean_e=mean_e, mean_w=mean_w,
         nf_e=nf_e, nf_w=nf_w, e_f=e_f, e_dev=e_dev, w_dev=w_dev)
print("\nSaved outputs/v6_frozen.npz")

# Results:
'''Frozen eccentricity e_f = 0.001011; 240,168 output times over one year

(a) osculating start (e = e_f, omega = 90): mean e 0.000610-0.001415, omega 66.5 to 113.5 deg -> NOT frozen   [41 s]
(b) ordinary start (e = 0.001, omega = 0):   mean e 0.000161-0.002186, omega -180 to 180 deg -> circulates

(c) targeting the mean e-vector:
    iteration 0: osculating start [0.       0.001011], orbit mean [-0.000403  0.001013]
    iteration 1: osculating start [0.000403 0.001009], orbit mean [-1.000e-06  1.009e-03]
    iteration 2: osculating start [0.000404 0.001012], orbit mean [0.       0.001011]
    iteration 3: osculating start [0.000404 0.001012], orbit mean [0.       0.001011]
    one year: mean e 0.001011-0.001014 (max 0.3% from e_f), omega 89.9-90.1 (max 0.10 deg from 90) -> frozen

Saved outputs/v6_frozen.npz'''
