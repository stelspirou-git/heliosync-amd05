import numpy as np
from amd05.constants import RE, DAY
from amd05 import secular as S

DEG_PER_DAY = np.degrees(1.0) * DAY        # converts rad/s to deg/day

print("Check 1: node drift rate (deg/day)")
for h, inc in [(1000, 53), (1000, 45), (400, 45), (1000, 90), (1000, 120)]:
    print(f"  {h:5d} km, {inc:3d} deg: {S.node_rate(RE + h, inc) * DEG_PER_DAY:9.4f}")

print("\nCheck 2: period of a 1,000 km, 45 deg orbit (min)")
print(f"  with J2 (nodal)  {2 * np.pi / S.u_rate(RE + 1000, 45) / 60:.4f}")
print(f"  Keplerian        {2 * np.pi / S.mean_motion(RE + 1000) / 60:.4f}")

print("\nCheck 3: sun-synchronous inclination (deg)")
for h in [500, 653.5, 1000]:
    print(f"  {h:6.1f} km: {S.sso_inclination(RE + h):.3f}")

print("\nCheck 4: frozen eccentricity")
for h, inc in [(1000, 90), (1000, 53), (2000, 90)]:
    print(f"  {h:5d} km, {inc:3d} deg: {S.frozen_e(RE + h, inc):.6f}")

print("\nCheck 5: one call, a whole array of inclinations at 1,000 km (deg/day)")
incs = np.array([0, 45, 75, 90, 98, 120, 180])
print("  ", np.round(S.node_rate(RE + 1000, incs) * DEG_PER_DAY, 4))

# To run in terminal: python check_02_secular.py