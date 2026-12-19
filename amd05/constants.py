import numpy as np
from datetime import datetime

# Earth constants as found in Vallado [12]
MU = 398600.4418    # km^3/s^2, gravitational parameter
RE = 6378.137       # km, equatorial radius (sets the scale of J2, J3)
J2 = 1.08263e-3     # oblateness: drives node and perigee precession
J3 = -2.5327e-6     # pear shape: sets the frozen eccentricity
WE = 7.292115e-5    # rad/s, Earth rotation (needed for the atmosphere co-rotation)

# Third bodies and radiation pressure (order-of-magnitude checks only)
P_SRP = 4.56e-6     # N/m^2     solar radiation pressure at 1 AU
MU_SUN = 1.32712e11 # km^3/s^2
MU_MOON = 4902.8    # km^3/s^2
AU = 1.495978707e8  # km

# Time
DAY = 86400.0                            # s
YEAR = 365.25 * DAY                      # s (Julian year)
SSO_RATE = 2 * np.pi / (365.2422 * DAY)  # rad/s: 360 deg per tropical year = 0.9856 deg/day

# Assumptions (Section 3) 
EPOCH = datetime(2027, 1, 1, 0, 0, 0)    # A1: common epoch for all AMD work packages
LIFETIMES_YR = (5, 10, 15)               # lifetimes counted from EPOCH

GRAZE_ALT = 100.0          # A9: line of sight must clear 100 km altitude
R_GRAZ = RE + GRAZE_ALT    # km: grazing radius
D_LIM = 6000.0             # A9: maximum link range, km

CD = 2.2                   # A5: drag coefficient
CR = 1.3                   # A5: radiation-pressure coefficient
AM_RANGE = (0.005, 0.02)   # A5: area-to-mass ratio range, m^2/kg
DB_FRAC = 0.10             # A5: ballistic-coefficient spread between satellites

SOLAR = {"min": dict(f107=69.0, ap=6.0),    # A4: Cycle 25 minimum
         "max": dict(f107=175.0, ap=11.0)}  # A4: Cycle 25 maximum

INJ = {"launcher": dict(da=10.0, di=0.1, dO=0.15),   # A6: 3-sigma errors (km, deg, deg)
       "trimmed":  dict(da=1.0,  di=0.01, dO=0.15)}  # after orbit trim; node not trimmed

# Representative orbits (Section 4.2) 
INFRA_ALT = [500, 1000, 1500, 2000]    # km
CUST_ALT = [200, 400, 600, 900]        # km
INCS = [0, 45, 75, 90, 98, 120, 180]   # deg
FLOOR_ALT = 500.0                      # km: infrastructure must stay above this
BUFFER_S = 180.0                       # s: about 3-minute emergency buffer

# Results from terminal run:
# python -c "from amd05.constants import *; print(MU, RE, J2, R_GRAZ, EPOCH); print(round(SSO_RATE*180/3.141592653589793*DAY, 4), 'deg/day')"
# Result: 
# 398600.4418 6378.137 0.00108263 6478.137 2027-01-01 00:00:00
# 0.9856 deg/day