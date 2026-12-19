# Injection-error Monte Carlo and fast mean-element propagation of many circular orbits (Section 4.8).
import numpy as np
from .constants import MU, RE, DAY, INJ
from .secular import rates


def sample_injection(case, n, rng):
    """n random injection errors (da km, di deg, dO deg): zero-mean Gaussians whose 3-sigma values
    are the A6 numbers for `case` ("launcher" or "trimmed")."""
    s = INJ[case]
    return (rng.normal(0, s["da"] / 3, n),
            rng.normal(0, s["di"] / 3, n),
            rng.normal(0, s["dO"] / 3, n))


def propagate_mean(a0, i_deg, O0, u0, t_out_days, rho_fn=None, B=0.0, dt_days=1.0):
    """Propagate many circular orbits at once in mean elements (a, Omega, u), inclination fixed.

    Node and argument of latitude advance at the secular J2 rates, re-evaluated at the current a;
    if rho_fn is given, a decays by drag. Midpoint (2nd-order Runge-Kutta) steps of dt_days.
    Returns a dict with arrays 't' (days), 'a' (km), 'O' and 'u' (rad), one row per output time.
    """
    a = np.array(a0, float, copy=True)
    i = np.broadcast_to(np.asarray(i_deg, float), a.shape)
    O = np.array(O0, float, copy=True) * np.ones_like(a)
    u = np.array(u0, float, copy=True) * np.ones_like(a)
    t_out = np.sort(np.atleast_1d(t_out_days).astype(float))
    out = {key: [] for key in ("t", "a", "O", "u")}

    def da_dt(av):                                    # drag decay, same formula as drag.adot
        if rho_fn is None or B == 0:
            return np.zeros_like(av)
        return -rho_fn(av - RE) * 1e9 * B * 1e-6 * np.sqrt(MU * av)

    t, dt, k = 0.0, dt_days * DAY, 0
    while k < len(t_out):
        if t >= t_out[k] * DAY - 1e-6:                # reached an output time: store, go to the next
            out["t"].append(t / DAY); out["a"].append(a.copy())
            out["O"].append(O.copy()); out["u"].append(u.copy())
            k += 1
            continue
        h = min(dt, t_out[k] * DAY - t)               # do not step past the next output time
        a_mid = a + 0.5 * h * da_dt(a)                # half step for the midpoint
        Od, _, _, ud = rates(a_mid, i)                # J2 rates at the midpoint
        a = a + h * da_dt(a_mid)
        O = O + h * Od
        u = u + h * ud
        t += h
    return {key: np.array(v) for key, v in out.items()}


