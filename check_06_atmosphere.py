# Step 6 check: NRLMSISE-00 through pymsis, point values and orbit averages.
import time
import numpy as np
from amd05 import atmosphere as atm

print("Check 1: density at 400 / 500 / 600 km, 1 Jan 2027 00:00 UTC, solar minimum (kg/m^3)")
dates = np.array([np.datetime64("2027-01-01T00:00")] * 3)
print("  ", atm.density(dates, np.array([0.0, 10.0, 20.0]), np.zeros(3), np.array([400.0, 500.0, 600.0]), "min"))

print("\nCheck 2: orbit-averaged density at 53 deg, 2,000 samples (kg/m^3)")
alts = [200, 400, 500, 700, 1000]
print("   altitude (km):", alts)
for sc in ["min", "max"]:
    vals = [atm.orbit_avg_density(h, 53, sc, nsamp=2000) for h in alts]
    print(f"   {sc}:", "  ".join(f"{v:.3e}" for v in vals))

print("\nCheck 3: solar max / solar min ratio at the same altitudes")
print("  ", "  ".join(f"{atm.orbit_avg_density(h, 53, 'max', nsamp=2000) / atm.orbit_avg_density(h, 53, 'min', nsamp=2000):.1f}" for h in alts))

t0 = time.time(); atm.orbit_avg_density(500, 53, "max", nsamp=20000)
print(f"\nOne 20,000-sample average takes {time.time() - t0:.2f} s")

# Result: 

# Check 1: density at 400 / 500 / 600 km, 1 Jan 2027 00:00 UTC, solar minimum (kg/m^3)
# [4.7376100e-13 5.0336512e-14 8.9762148e-15]

# Check 2: orbit-averaged density at 53 deg, 2,000 samples (kg/m^3)
# altitude (km): [200, 400, 500, 700, 1000]
# min: 1.809e-10  7.544e-13  9.536e-14  5.945e-15  1.160e-15
# max: 3.238e-10  5.811e-12  1.288e-12  9.405e-14  6.008e-15

# Check 3: solar max / solar min ratio at the same altitudes
# 1.8  7.7  13.5  15.8  5.2

# One 20,000-sample average takes 1.77 s
