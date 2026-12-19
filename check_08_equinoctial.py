# Step 8 check: 
# verification test V5, equatorial orbits (0 and 180 deg), Cartesian vs equinoctial elements.
import time
import numpy as np
from amd05.constants import RE, DAY
from amd05 import propagate as P

t = np.linspace(0, 30 * DAY, 721)                     # 30 days, output every hour
a = RE + 500

print("V5: 500 km equatorial orbits, J2 + J3, 30 days (criterion: < 100 m)")
for inc in [0, 180]:
    t0 = time.time()
    X_cart = P.propagate(P.coe2rv(a, 0.0, inc, 0, 0, 0), t, rtol=1e-12, atol=1e-12)
    X_mee = P.propagate_mee(np.array([a, 0, 0, 0, 0, 0.0]), t, retrograde=(inc == 180))
    diff_m = np.max(np.linalg.norm(X_cart[:, :3] - X_mee[:, :3], axis=1)) * 1e3
    print(f"  i = {inc:3d} deg: max position difference {diff_m:.3f} m  -> {'PASS' if diff_m < 100 else 'FAIL'}"
          f"   [{time.time() - t0:.1f} s]")

print("\nStart states (position km, velocity km/s): the 180 deg orbit runs the opposite way round")
for inc in [0, 180]:
    s = P.mee2rv(np.array([a, 0, 0, 0, 0, 0.0]))
    if inc == 180:
        s = np.concatenate([P.FLIP @ s[:3], P.FLIP @ s[3:]])
    print(f"  i = {inc:3d} deg: r = {np.round(s[:3], 3)}, v = {np.round(s[3:], 4)}")

# Result:
'''V5: 500 km equatorial orbits, J2 + J3, 30 days (criterion: < 100 m)
  i =   0 deg: max position difference 0.204 m  -> PASS   [21.3 s]
  i = 180 deg: max position difference 0.205 m  -> PASS   [35.4 s]

Start states (position km, velocity km/s): the 180 deg orbit runs the opposite way round
  i =   0 deg: r = [6878.137    0.       0.   ], v = [-0.      7.6126  0.    ]
  i = 180 deg: r = [6878.137    0.       0.   ], v = [ 0.     -7.6126  0.    ]'''
