# Step 5 check: verification tests V1-V3 of the numerical propagator.
import time
import numpy as np
from scipy.optimize import brentq
from amd05.constants import MU, RE, DAY
from amd05 import secular as S
from amd05 import propagate as P

DEG_PER_DAY = np.degrees(1.0) * DAY
t = np.linspace(0, 30 * DAY, 3001)             # 30 days, output every ~14 min
s0 = P.coe2rv(RE + 1000, 0.0, 53, 0, 0, 0)     # 1,000 km circular, 53 deg

print(f"Start: r = {np.round(s0[:3], 3)} km, v = {np.round(s0[3:], 4)} km/s")

# V1: energy is conserved when only two-body gravity acts
print("\nV1: two-body energy conservation over 30 days")
for rtol, atol in [(1e-10, 1e-9), (1e-12, 1e-12)]:
    t0 = time.time()
    X = P.propagate(s0, t, rtol=rtol, atol=atol, j2=False, j3=False)
    E = 0.5 * np.sum(X[:, 3:] ** 2, axis=1) - MU / np.linalg.norm(X[:, :3], axis=1)   # specific energy
    err = np.max(np.abs(E / E[0] - 1))
    verdict = "PASS" if err < 1e-10 else "FAIL"
    print(f"  rtol {rtol:.0e}: max relative energy error {err:.3e}  -> {verdict} (criterion 1e-10)   [{time.time() - t0:.1f} s]")

# V2: numerical node drift matches the secular J2 rate
print("\nV2: node rate, numerical (J2 only) vs secular formula, 1,000 km / 53 deg")
X = P.propagate(s0, t, j3=False)
num = np.polyfit(t, P.node_from_states(X), 1)[0]       # slope of node angle vs time = node rate
ana = S.node_rate(RE + 1000, 53)
print(f"  numerical {num * DEG_PER_DAY:.6f} deg/day, secular {ana * DEG_PER_DAY:.6f} deg/day, "
      f"difference {100 * abs(num / ana - 1):.3f}%  -> {'PASS' if abs(num / ana - 1) < 0.01 else 'FAIL'} (criterion 1%)")

# V3: a sun-synchronous orbit's node turns at 0.9856 deg/day
print("\nV3: sun-synchronous orbit at 98 deg")
a_sso = brentq(lambda a: S.sso_inclination(a) - 98.0, RE + 300, RE + 1500)     # altitude where 98 deg is SSO
X = P.propagate(P.coe2rv(a_sso, 0.0, 98, 0, 0, 0), t, j3=False)
num = np.polyfit(t, P.node_from_states(X), 1)[0] * DEG_PER_DAY
print(f"  SSO altitude {a_sso - RE:.1f} km; numerical node rate {num:.4f} deg/day (target 0.9856); "
      f"difference {100 * abs(num / 0.98565 - 1):.2f}%")

# Results:
# Start: r = [7378.137    0.       0.   ] km, v = [0.     4.4234 5.8701] km/s

# V1: two-body energy conservation over 30 days
# rtol 1e-10: max relative energy error 1.141e-09  -> FAIL (criterion 1e-10)   [2.5 s]
# rtol 1e-12: max relative energy error 8.193e-12  -> PASS (criterion 1e-10)   [4.1 s]

# V2: node rate, numerical (J2 only) vs secular formula, 1,000 km / 53 deg
# numerical -3.615027 deg/day, secular -3.601752 deg/day, difference 0.369%  -> PASS (criterion 1%)

# V3: sun-synchronous orbit at 98 deg
# SSO altitude 653.5 km; numerical node rate 0.9900 deg/day (target 0.9856); difference 0.44%