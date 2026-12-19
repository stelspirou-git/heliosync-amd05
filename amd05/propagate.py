# Numerical orbit propagation: 
# Cartesian equations of motion with J2 and J3 (Eqs. 4.1-4.3).
import math
import numpy as np
from scipy.integrate import solve_ivp
from .constants import MU, RE, J2, J3

def coe2rv(a, e, i_deg, O_deg, w_deg, nu_deg):
# Classical orbital elements -> Cartesian state [x, y, z, vx, vy, vz] (km, km/s), Earth-centred inertial frame.
    i, O, w, nu = np.radians([i_deg, O_deg, w_deg, nu_deg])
    p = a * (1 - e ** 2)              # semi-latus rectum
    r = p / (1 + e * np.cos(nu))      # orbit equation
    r_pf = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])                     # position in the orbit plane
    v_pf = np.sqrt(MU / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])      # velocity in the orbit plane
    cO, sO, ci, si, cw, sw = np.cos(O), np.sin(O), np.cos(i), np.sin(i), np.cos(w), np.sin(w)
    R = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci,  sO * si],   # rotation: R3(-O) R1(-i) R3(-w)
                  [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                  [sw * si,                 cw * si,                  ci     ]])
    return np.concatenate([R @ r_pf, R @ v_pf])

def eom(t, s, j2=True, j3=True):
# Equations of motion: ds/dt = [v, a_two-body + a_J2 + a_J3]. s = [x, y, z, vx, vy, vz].
    x, y, z, vx, vy, vz = s
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    r3 = r2 * r
    ax, ay, az = -MU * x / r3, -MU * y / r3, -MU * z / r3 # two-body
    zr2 = z * z / r2                                      # (z/r)^2 = sin^2(latitude)
    if j2:
        f = -1.5 * J2 * MU * RE ** 2 / (r3 * r2)          # -(3/2) J2 mu R^2 / r^5
        ax += f * x * (1 - 5 * zr2)
        ay += f * y * (1 - 5 * zr2)
        az += f * z * (3 - 5 * zr2)
    if j3:
        g = -2.5 * J3 * MU * RE ** 3 / (r3 * r2 * r2)     # -(5/2) J3 mu R^3 / r^7
        q = 3 * z - 7 * z ** 3 / r2
        ax += g * x * q
        ay += g * y * q
        az += g * (6 * z * z - 7 * z ** 4 / r2 - 0.6 * r2)
    return [vx, vy, vz, ax, ay, az]

def propagate(s0, t_eval, rtol=1e-10, atol=1e-9, j2=True, j3=True):
# Integrate from state s0 and return the states at the times t_eval (s), one row per time."""
    sol = solve_ivp(eom, (t_eval[0], t_eval[-1]), s0, method="DOP853",
                    t_eval=t_eval, rtol=rtol, atol=atol, args=(j2, j3))
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T

def node_from_states(X):
# Right ascension of the ascending node (rad, unwrapped) of every row of a state array X.
    h = np.cross(X[:, :3], X[:, 3:])                    # angular momentum, normal to the orbit plane
    return np.unwrap(np.arctan2(h[:, 0], -h[:, 1]))     # node direction = z x h; unwrap removes the 360 deg jumps



# Vector form of the J2 and J3 accelerations (used by the equinoctial propagator) 

def acc_j2(r):
# J2 acceleration (km/s^2) at position r (km), same formula as in eom().
    x, y, z = r
    rn = np.sqrt(x * x + y * y + z * z)
    zr2 = (z / rn) ** 2
    f = -1.5 * J2 * MU * RE ** 2 / rn ** 5
    return np.array([f * x * (1 - 5 * zr2), f * y * (1 - 5 * zr2), f * z * (3 - 5 * zr2)])


def acc_j3(r, j3=J3):
# J3 acceleration (km/s^2) at position r (km). j3 is passed in so its sign can be flipped (see FLIP).
    x, y, z = r
    rn = np.sqrt(x * x + y * y + z * z)
    f = -2.5 * j3 * MU * RE ** 3 / rn ** 7
    return np.array([f * x * (3 * z - 7 * z ** 3 / rn ** 2),
                     f * y * (3 * z - 7 * z ** 3 / rn ** 2),
                     f * (6 * z ** 2 - 7 * z ** 4 / rn ** 2 - 0.6 * rn ** 2)])


# Modified equinoctial elements, for equatorial orbits (OI-2)
# Elements (p, f, g, h, k, L): p = semi-latus rectum, (f, g) = eccentricity vector,
# (h, k) = tan(i/2) times the node direction, L = true longitude. They stay finite at e = 0 and i = 0,
# where the classical node and perigee are undefined. They break at i = 180 deg (tan 90 deg), so a
# retrograde orbit is propagated in a frame turned 180 deg about x, where it becomes prograde.

FLIP = np.diag([1.0, -1.0, -1.0])        # 180 deg turn about x: y -> -y, z -> -z


def mee2rv(m):
# Modified equinoctial elements -> Cartesian state (km, km/s).
    p, f, g, h, k, L = m
    a2 = h * h - k * k
    s2 = 1 + h * h + k * k
    w = 1 + f * np.cos(L) + g * np.sin(L)
    r = p / w
    cL, sL = np.cos(L), np.sin(L)
    rv = r / s2 * np.array([cL + a2 * cL + 2 * h * k * sL,
                            sL - a2 * sL + 2 * h * k * cL,
                            2 * (h * sL - k * cL)])
    vv = -1 / s2 * np.sqrt(MU / p) * np.array([sL + a2 * sL - 2 * h * k * cL + g - 2 * f * h * k + a2 * g,
                                               -cL + a2 * cL + 2 * h * k * sL - f + 2 * g * h * k + a2 * f,
                                               -2 * (h * cL + k * sL + f * h + g * k)])
    return np.concatenate([rv, vv])


def eom_mee(t, m, j3sign=1.0):
# Gauss variational equations in modified equinoctial elements, J2 + J3.
    p, f, g, h, k, L = m
    s = mee2rv(m)
    r, v = s[:3], s[3:]
    ad = acc_j2(r) + acc_j3(r, j3sign * J3)              # perturbing acceleration
    rh = r / np.linalg.norm(r)                           # radial unit vector
    hv = np.cross(r, v)
    hh = hv / np.linalg.norm(hv)                         # orbit-normal unit vector
    th = np.cross(hh, rh)                                # along-track unit vector
    dr, dt, dn = ad @ rh, ad @ th, ad @ hh               # radial, transverse, normal components
    cL, sL = np.cos(L), np.sin(L)
    w = 1 + f * cL + g * sL
    s2 = 1 + h * h + k * k
    q = np.sqrt(p / MU)
    return np.array([
        2 * p / w * q * dt,
        q * (dr * sL + ((w + 1) * cL + f) * dt / w - (h * sL - k * cL) * g * dn / w),
        q * (-dr * cL + ((w + 1) * sL + g) * dt / w + (h * sL - k * cL) * f * dn / w),
        q * s2 * cL * dn / (2 * w),
        q * s2 * sL * dn / (2 * w),
        np.sqrt(MU * p) * (w / p) ** 2 + q * (h * sL - k * cL) * dn / w])


def propagate_mee(m0, t_eval, retrograde=False, rtol=1e-12, atol=1e-12):
# Propagate equinoctial elements and return Cartesian states (true frame), one row per time.
# For a retrograde orbit, give m0 in the flipped frame and set retrograde=True.
    j3sign = -1.0 if retrograde else 1.0                 # J3 is odd in z, so it changes sign in the flipped frame
    sol = solve_ivp(lambda t, m: eom_mee(t, m, j3sign), (t_eval[0], t_eval[-1]), m0, method="DOP853",
                    t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    out = np.array([mee2rv(m) for m in sol.y.T])
    if retrograde:                                       # turn back into the true frame
        out[:, :3] = out[:, :3] @ FLIP.T
        out[:, 3:] = out[:, 3:] @ FLIP.T
    return out
