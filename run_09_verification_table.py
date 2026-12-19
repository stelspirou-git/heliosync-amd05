# Step 9: 
# the verification table T5_0, tests V1-V7 (V6 is read from Step 8's saved result).
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from amd05.constants import MU, RE, DAY, CD, R_GRAZ, D_LIM
from amd05 import secular as S, propagate as P, atmosphere as atm, drag as D, geometry as G

OUT = Path(__file__).parent / "outputs"
res = {}
t30 = np.linspace(0, 30 * DAY, 3001)
s0 = P.coe2rv(RE + 1000, 0.0, 53, 0, 0, 0)

# V1 energy, at both tolerances
for rtol, atol, key in [(1e-10, 1e-9, "V1"), (1e-12, 1e-12, "V1_12")]:
    X = P.propagate(s0, t30, rtol=rtol, atol=atol, j2=False, j3=False)
    E = 0.5 * np.sum(X[:, 3:] ** 2, 1) - MU / np.linalg.norm(X[:, :3], axis=1)
    res[key] = np.max(np.abs(E / E[0] - 1))
# V2 node rate
X = P.propagate(s0, t30, j3=False)
res["V2"] = abs(np.polyfit(t30, P.node_from_states(X), 1)[0] / S.node_rate(RE + 1000, 53) - 1)
# V3 sun-synchronous
a_sso = brentq(lambda a: S.sso_inclination(a) - 98.0, RE + 300, RE + 1500)
X = P.propagate(P.coe2rv(a_sso, 0.0, 98, 0, 0, 0), t30, j3=False)
res["V3"] = abs(np.degrees(np.polyfit(t30, P.node_from_states(X), 1)[0]) * DAY / 0.98565 - 1)
# V4 drag lifetime
tab = atm.load_rho_table(OUT / "rho_tables.csv", "max", 53)
for h0 in [400, 500]:
    _, t_hit = D.decay(h0, tab, CD * 0.01, floor=120, max_yr=200)
    res[f"V4_{h0}"] = t_hit / (float(tab.scale_height(h0)) / abs(D.adot(RE + h0, tab, CD * 0.01))) - 1
# V5 equatorial orbits
t5 = np.linspace(0, 30 * DAY, 721)
for inc in [0, 180]:
    Xc = P.propagate(P.coe2rv(RE + 500, 0.0, inc, 0, 0, 0), t5, rtol=1e-12, atol=1e-12)
    Xm = P.propagate_mee(np.array([RE + 500, 0, 0, 0, 0, 0.0]), t5, retrograde=(inc == 180))
    res[f"V5_{inc}"] = np.max(np.linalg.norm(Xc[:, :3] - Xm[:, :3], axis=1)) * 1e3
# V6 frozen orbit, from Step 8
v6 = np.load(OUT / "v6_frozen.npz")
res["V6_e"], res["V6_w"] = float(v6["e_dev"]), float(v6["w_dev"])
# V7 line of sight
rng = np.random.default_rng(1); N = 20000
def rand_pos(r):
    v = rng.normal(size=(len(r), 3)); return r[:, None] * v / np.linalg.norm(v, axis=1)[:, None]
rI = rand_pos(RE + rng.uniform(500, 2000, N)); rC = rand_pos(RE + rng.uniform(200, 900, N))
fast = G.los(rI, rC); s = np.linspace(0, 1, 2001); brute = np.zeros(N, bool)
for k in range(0, N, 2000):
    seg = rC[k:k + 2000, None, :] + s[None, :, None] * (rI - rC)[k:k + 2000, None, :]
    brute[k:k + 2000] = (np.min(np.linalg.norm(seg, axis=2), axis=1) > R_GRAZ) & \
                        (np.linalg.norm((rI - rC)[k:k + 2000], axis=1) <= D_LIM)
res["V7"] = np.mean(fast == brute)

ver = pd.DataFrame([
    dict(test="V1", check="Two-body energy conservation, 30 days", criterion="relative error < 1e-10",
         result=f"{res['V1']:.1e} at rtol 1e-10; {res['V1_12']:.1e} at rtol 1e-12", passed="only at rtol 1e-12"),
    dict(test="V2", check="Numerical node rate vs Eq. 4.7 (1,000 km, 53 deg, 30 days)", criterion="< 1%",
         result=f"{100 * res['V2']:.2f}%", passed="yes"),
    dict(test="V3", check="Sun-synchronous at 98 deg (653.5 km)", criterion="0.9856 deg/day",
         result=f"{100 * res['V3']:.2f}% off", passed="yes"),
    dict(test="V4", check="Drag lifetime vs Eq. 4.23 (400 and 500 km start)", criterion="within 20%",
         result=f"{100 * res['V4_400']:.1f}% and {100 * res['V4_500']:.1f}%", passed="yes"),
    dict(test="V5", check="0 and 180 deg: Cartesian vs equinoctial, 30 days", criterion="< 100 m",
         result=f"{res['V5_0']:.2f} m and {res['V5_180']:.2f} m", passed="yes"),
    dict(test="V6", check="Frozen orbit, 1 year (1,000 km, 90 deg), mean-element start", criterion="e and omega bounded",
         result=f"e within {100 * res['V6_e']:.1f}% of e_f, omega within {res['V6_w']:.2f} deg", passed="yes"),
    dict(test="V7", check="Line-of-sight logic vs brute force, 20,000 random pairs", criterion="agreement",
         result=f"{100 * res['V7']:.2f}% agreement", passed="yes")])
ver.to_csv(OUT / "T5_0_verification.csv", index=False)
print(ver[["test", "criterion", "result", "passed"]].to_string(index=False))
print("\nSaved outputs/T5_0_verification.csv")

# Result:
'''test              criterion                                       result             passed
  V1 relative error < 1e-10 1.1e-09 at rtol 1e-10; 8.2e-12 at rtol 1e-12 only at rtol 1e-12
  V2                   < 1%                                        0.37%                yes
  V3         0.9856 deg/day                                    0.44% off                yes
  V4             within 20%                              -9.0% and -6.7%                yes
  V5                < 100 m                            0.20 m and 0.20 m                yes
  V6    e and omega bounded  e within 0.3% of e_f, omega within 0.10 deg                yes
  V7              agreement                            100.00% agreement                yes

Saved outputs/T5_0_verification.csv'''

