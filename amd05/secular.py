# Secular J2 model: 
# long-term drift rates of circular/near-circular orbits (Section 4.3).

import numpy as np
from .constants import MU, RE, J2, J3, SSO_RATE


def mean_motion(a):
# Keplerian mean motion n = sqrt(mu / a^3), rad/s. a in km (number or array).
    return np.sqrt(MU / np.asarray(a, float) ** 3)


def rates(a, i_deg, e=0.0):
# Secular J2 rates in rad/s: (dOmega/dt, domega/dt, dM/dt, du/dt).
# dOmega/dt = -(3/2) n J2 (R/p)^2 cos i                                   node
# domega/dt =  (3/4) n J2 (R/p)^2 (5 cos^2 i - 1)                         perigee
# dM/dt     =  n [1 + (3/4) J2 (R/p)^2 sqrt(1-e^2) (3 cos^2 i - 1)]       mean anomaly
# du/dt     =  domega/dt + dM/dt                                          argument of latitude

    a = np.asarray(a, float)
    i = np.radians(i_deg)         # degrees in, radians inside
    n = mean_motion(a)
    p = a * (1 - e ** 2)          # semi-latus rectum (= a for a circular orbit)
    k = n * J2 * (RE / p) ** 2    # common factor of all three J2 terms
    c = np.cos(i)
    Od = -1.5 * k * c
    wd = 0.75 * k * (5 * c ** 2 - 1)
    Md = n * (1 + 0.75 * J2 * (RE / p) ** 2 * np.sqrt(1 - e ** 2) * (3 * c ** 2 - 1))
    return Od, wd, Md, wd + Md


def node_rate(a, i_deg):
# dOmega/dt (rad/s): how fast the orbital plane turns about Earth's axis.
    return rates(a, i_deg)[0]


def u_rate(a, i_deg):
# du/dt (rad/s): how fast the satellite moves round its orbit, measured from the node.
    return rates(a, i_deg)[3]


def frozen_e(a, i_deg):
# Frozen eccentricity e_f = -(J3 / 2 J2) (R/a) sin i, with omega = 90 deg.
    return -(J3 / (2 * J2)) * (RE / np.asarray(a, float)) * np.sin(np.radians(i_deg))


def sso_inclination(a):
# Inclination (deg) whose node rate equals the sun-synchronous rate, circular orbit.
    n = mean_motion(a)
    c = -SSO_RATE / (1.5 * n * J2 * (RE / a) ** 2)     # node-rate equation solved for cos i
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

# Relative geometry of two orbits (Section 4.3) 

def plane_angle(iI_deg, iC_deg, dO):
# Angle between two orbital planes, rad. dO = difference in node (rad).
# cos(theta) = cos iI cos iC + sin iI sin iC cos(dOmega)

    iI = np.radians(iI_deg)
    iC = np.radians(iC_deg)
    c = np.cos(iI) * np.cos(iC) + np.sin(iI) * np.sin(iC) * np.cos(dO)
    return np.arccos(np.clip(c, -1, 1))       # clip guards against round-off just outside [-1, 1]


def synodic_period(aI, iI, aC, iC):
# Plane realignment period T_syn = 2 pi / |dOmega_I/dt - dOmega_C/dt|,
# s (inf if the rates are equal).

    d = np.abs(node_rate(aI, iI) - node_rate(aC, iC))
    with np.errstate(divide="ignore"):         # 2 pi / 0 -> inf without a warning
        return np.where(d > 0, 2 * np.pi / d, np.inf)


def phasing_period(aI, iI, aC, iC):
# In-plane phasing period T_ph = 2 pi / |du_I/dt - du_C/dt|, 
# s: how often one satellite laps the other.

    d = np.abs(u_rate(aI, iI) - u_rate(aC, iC))
    with np.errstate(divide="ignore"):
        return np.where(d > 0, 2 * np.pi / d, np.inf)

def rate_match_inclination(aI, aC, iC_deg):
    """Infrastructure inclination (deg) whose secular node rate equals the customer's:
    cos iI = cos iC (aI/aC)^3.5 (circular orbits). NaN where no such inclination exists."""
    c = np.cos(np.radians(iC_deg)) * (np.asarray(aI, float) / np.asarray(aC, float)) ** 3.5
    out = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return np.where(np.abs(c) <= 1, out, np.nan)
    