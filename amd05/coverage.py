# Walker constellations and line-of-sight coverage of customer orbits (Section 4.5).
import json
from pathlib import Path
import numpy as np
from .constants import RE, DAY, CUST_ALT, INCS
from .geometry import los, gaps
from .secular import node_rate, u_rate


def walker(T, P, F, inc_deg, a, star=False):
    """Walker pattern T/P/F: T satellites in P equally spaced planes, S = T/P per plane, with an
    inter-plane phase offset of F x 360/T deg. Delta: planes spread over 360 deg of node;
    star (polar): over 180 deg. Returns per-satellite arrays a (km), i, O0, u0 (rad)."""
    S = T // P                                     # satellites per plane
    spread = np.pi if star else 2 * np.pi
    plane = np.repeat(np.arange(P), S)             # 0,0,0,1,1,1,...  plane number of each satellite
    slot = np.tile(np.arange(S), P)                # 0,1,2,0,1,2,...  slot number within its plane
    O0 = plane * spread / P                        # node of each plane
    u0 = slot * 2 * np.pi / S + plane * 2 * np.pi * F / T     # position in the plane, with the F offset
    n = P * S
    return dict(a=np.full(n, float(a)), i=np.full(n, np.radians(inc_deg)), O0=O0, u0=u0)


def with_rates(sats):
    """Add each satellite's secular J2 node rate 'Od' and argument-of-latitude rate 'ud' (rad/s)."""
    i_deg = np.degrees(sats["i"])
    sats = dict(sats)
    sats["Od"] = node_rate(sats["a"], i_deg)
    sats["ud"] = u_rate(sats["a"], i_deg)
    return sats


def circ_pos(a, i, O, u):
    """Position (km) on a circular orbit with radius a, inclination i, node O, argument of latitude u (rad)."""
    cO, sO, ci, si, cu, su = np.cos(O), np.sin(O), np.cos(i), np.sin(i), np.cos(u), np.sin(u)
    return np.stack([a * (cO * cu - sO * su * ci), a * (sO * cu + cO * su * ci), a * su * si], axis=-1)


def positions(sats, t):
    """Positions of every satellite at times t (s): array (len(t), n_sats, 3).
    Mean elements advance linearly at the secular J2 rates: O = O0 + Od t, u = u0 + ud t."""
    t = np.atleast_1d(t)[:, None]                  # column of times x row of satellites
    return circ_pos(sats["a"][None, :], sats["i"][None, :],
                    sats["O0"][None, :] + sats["Od"][None, :] * t,
                    sats["u0"][None, :] + sats["ud"][None, :] * t)


def visible(const, cust, t, chunk=40):
    """(n_customers, len(t)) True where at least one constellation satellite is in line of sight.
    Times are handled `chunk` at a time to limit memory."""
    t = np.atleast_1d(t)
    out = np.zeros((len(cust["a"]), len(t)), bool)
    for k in range(0, len(t), chunk):
        tt = t[k:k + chunk]
        rI = positions(const, tt)                  # (nt, n_infra, 3)
        rC = positions(cust, tt)                   # (nt, n_cust, 3)
        v = los(rI[:, None, :, :], rC[:, :, None, :])    # (nt, n_cust, n_infra): every pair at once
        out[:, k:k + chunk] = v.any(axis=2).T      # any satellite in view
    return out


def grid_points(n, r):
    """n points spread evenly over a sphere of radius r (Fibonacci sphere), fixed in inertial space."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)                 # polar angle: equal-area bands
    th = np.pi * (1 + 5 ** 0.5) * k                # longitude: golden-angle steps
    return r * np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], -1)


def point_coverage(const, pts, t, chunk=20):
    """(n_points, len(t)) True where at least one constellation satellite sees the fixed point."""
    t = np.atleast_1d(t)
    out = np.zeros((len(pts), len(t)), bool)
    for k in range(0, len(t), chunk):
        rI = positions(const, t[k:k + chunk])
        v = los(rI[:, None, :, :], pts[None, :, None, :])
        out[:, k:k + chunk] = v.any(axis=2).T
    return out


def customer_set(n_raan):
    """The 28 representative customer orbits (4 altitudes x 7 inclinations), each at n_raan starting
    nodes spread over 360 deg (and staggered starting phases), with their J2 rates."""
    a, i, O, u = [], [], [], []
    for h in CUST_ALT:
        for inc in INCS:
            for k in range(n_raan):
                a.append(RE + h)
                i.append(np.radians(inc))
                O.append(2 * np.pi * k / n_raan)
                u.append(np.radians(37.0 * k))
    return with_rates(dict(a=np.array(a), i=np.array(i), O0=np.array(O), u0=np.array(u)))

WINDOW = np.arange(0, DAY, 30.0)                   # one day at 30 s steps


def window_stats(const, cust, t0, window=WINDOW):
    """Coverage of every customer in one window starting at t0 (s after the epoch):
    share of the window in view, and longest gap (s). Constellation and customers both drift from the epoch."""
    vis = visible(const, cust, t0 + window)
    avail = vis.mean(axis=1)
    dt = window[1] - window[0]
    longest = np.array([(gaps(v, dt)[0].max() if (~v).any() else 0.0) for v in vis])
    return avail, longest

def reference_constellation(name, sizes_file):
    """RC-1 (polar Walker star) or RC-2 (53 deg Walker delta) at 1,000 km, as sized in Step 11
    and saved in sizes_file. Returns (satellites without rates, inclination in deg)."""
    sizes = json.loads(Path(sizes_file).read_text())
    inc, star = {"RC-1": (90, True), "RC-2": (53, False)}[name]
    c = sizes[name]
    return walker(c["T"], c["P"], c["F"], inc, RE + 1000.0, star=star), inc
