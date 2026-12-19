# Drag: 
# semi-major-axis decay, lifetime, make-up dv and differential drag (Section 4.6).
import numpy as np
from scipy.integrate import solve_ivp
from .constants import MU, RE, YEAR, DAY
from .secular import mean_motion


def adot(a, rho_fn, B):
# Orbit-averaged decay rate da/dt = -rho B sqrt(mu a), km/s (circular orbit).
# a in km; rho_fn(altitude_km) -> kg/m^3; B = C_D A/m in m^2/kg.

    rho = rho_fn(a - RE) * 1e9                 # kg/m^3 -> kg/km^3
    return -rho * B * 1e-6 * np.sqrt(MU * a)   # B: m^2/kg -> km^2/kg


def decay(alt0, rho_fn, B, t_end_yr=15, floor=None, max_yr=None, reentry_alt=150.0):
# Integrate da/dt from alt0 (km). Stops at the end time, or when the altitude reaches `floor`
# (if given) or the re-entry altitude. Returns (solution, time the stop altitude was reached in s or nan).

    a0 = RE + alt0
    t_end = (max_yr or t_end_yr) * YEAR
    stop_alt = floor if floor is not None else reentry_alt

    def hit(t, y):                         # event: zero when the altitude reaches stop_alt
        return y[0] - (RE + stop_alt)
    hit.terminal = True                    # stop the integration there
    hit.direction = -1                     # only when crossing downwards

    sol = solve_ivp(lambda t, y: [adot(y[0], rho_fn, B)], (0, t_end), [a0], method="LSODA",
                    events=hit, max_step=5 * DAY, rtol=1e-8, atol=1e-6, dense_output=True)
    t_hit = sol.t_events[0][0] if len(sol.t_events[0]) else np.nan
    return sol, t_hit


def dv_drag_per_year(alt, rho_fn, B):
# Make-up dv per year to hold the altitude: drag deceleration (1/2) rho B v^2 times one year, m/s.

    a = RE + alt
    v = np.sqrt(MU / a) * 1e3              # m/s
    return 0.5 * rho_fn(alt) * B * v ** 2 * YEAR


def diff_drag_separation(alt, rho_fn, B, dB_frac, t):
# Along-track separation (km) after time t (s) between two satellites whose ballistic
# coefficients differ by dB_frac: ds = -(3/4) n d(da/dt) t^2.

    a = RE + alt
    d_adot = adot(a, rho_fn, B * dB_frac)  # difference in decay rate
    return -0.75 * mean_motion(a) * d_adot * np.asarray(t) ** 2

