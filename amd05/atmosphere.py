# Atmosphere: NRLMSISE-00 density (through pymsis) and orbit-averaged density tables (Section 4.4).
import numpy as np
import pandas as pd
from pymsis import msis
from .constants import SOLAR, EPOCH


def density(dates, lons, lats, alts, scenario):
# NRLMSISE-00 total mass density (kg/m^3) at matching arrays of points.
# dates: numpy datetime64 array; lons, lats in deg; alts in km; scenario "min" or "max" (A4 solar inputs).

    sc = SOLAR[scenario]
    n = len(alts)
    f107 = np.full(n, sc["f107"])                     # daily F10.7 held at the scenario value
    aps = np.full((n, 7), sc["ap"])                   # the 7 geomagnetic Ap inputs, all held at the scenario value
    out = msis.calculate(dates, lons, lats, alts, f107s=f107, f107as=f107, aps=aps, version=0)   # version 0 = NRLMSISE-00
    return np.asarray(out)[..., 0].reshape(-1)        # column 0 = total mass density


def orbit_avg_density(alt, inc_deg, scenario, nsamp=4000, seed=0):
# Average density seen by a circular orbit: random points along the orbit (argument of latitude),
# random longitude (local solar time) and random time in the first year after the epoch.

    rng = np.random.default_rng(seed)                                  # fixed seed -> the same numbers every run
    u = rng.uniform(0, 2 * np.pi, nsamp)                               # position along the orbit
    lat = np.degrees(np.arcsin(np.sin(np.radians(inc_deg)) * np.sin(u)))   # latitude reached at that position
    lon = rng.uniform(-180, 180, nsamp)
    secs = rng.uniform(0, 365.25 * 86400, nsamp)
    dates = np.datetime64(EPOCH) + (secs * 1e3).astype("timedelta64[ms]")
    return float(np.mean(density(dates, lon, lat, np.full(nsamp, float(alt)), scenario)))


class RhoTable:
# Density versus altitude from a table: straight-line interpolation of log(density),
# extended beyond the table ends with the end slope (constant scale height).

    def __init__(self, alts, rhos):
        self.alts = np.asarray(alts, float)
        self.log_rho = np.log(np.asarray(rhos, float))

    def __call__(self, h):
        h = np.asarray(h, float)
        a, L = self.alts, self.log_rho
        slope_hi = (L[-1] - L[-2]) / (a[-1] - a[-2])
        slope_lo = (L[1] - L[0]) / (a[1] - a[0])
        log_rho = (np.interp(h, a, L)                                   # inside the table (clamped outside)
                   + np.where(h > a[-1], (h - a[-1]) * slope_hi, 0.0)   # above the top: extend the last slope
                   + np.where(h < a[0], (h - a[0]) * slope_lo, 0.0))    # below the bottom: extend the first slope
        return np.exp(log_rho)

    def scale_height(self, h):
# Local density scale height H = -1 / (d ln rho / dh), km.
        mid = 0.5 * (self.alts[1:] + self.alts[:-1])
        return -1.0 / np.interp(h, mid, np.diff(self.log_rho) / np.diff(self.alts))


def load_rho_table(csv_path, scenario, inc_deg):
# RhoTable for a solar scenario from the saved tables, at the nearest tabulated |inclination|
# (density depends on |sin i| only, so a retrograde orbit uses 180 - i).
    df = pd.read_csv(csv_path)
    i_eff = inc_deg if inc_deg <= 90 else 180 - inc_deg
    i_tab = min(df.inc_deg.unique(), key=lambda x: abs(x - i_eff))
    d = df[(df.scenario == scenario) & (df.inc_deg == i_tab)]
    return RhoTable(d.alt_km.values, d.rho_kg_m3.values)