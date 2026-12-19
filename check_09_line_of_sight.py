# Step 9 check: 
# verification test V7, the line-of-sight function against brute-force sampling.
import time
import numpy as np
from amd05.constants import RE, R_GRAZ, D_LIM
from amd05 import geometry as G

rng = np.random.default_rng(1)
N = 20000


def random_positions(radii):
# Points at the given radii in uniformly random directions.
    v = rng.normal(size=(len(radii), 3))
    return radii[:, None] * v / np.linalg.norm(v, axis=1)[:, None]


rI = random_positions(RE + rng.uniform(500, 2000, N))     # infrastructure: 500-2,000 km
rC = random_positions(RE + rng.uniform(200, 900, N))      # customers: 200-900 km

t0 = time.time()
fast = G.los(rI, rC)
print(f"los(): {N:,} pairs in {1000 * (time.time() - t0):.1f} ms, {fast.mean():.1%} in view")

# Brute force: 2,001 points along each line; the link is clear if none of them is below the grazing radius
t0 = time.time()
s = np.linspace(0, 1, 2001)
brute = np.zeros(N, bool)
for k in range(0, N, 2000):                               # 2,000 pairs at a time to limit memory
    seg = rC[k:k + 2000, None, :] + s[None, :, None] * (rI - rC)[k:k + 2000, None, :]
    clear = np.min(np.linalg.norm(seg, axis=2), axis=1) > R_GRAZ
    in_range = np.linalg.norm((rI - rC)[k:k + 2000], axis=1) <= D_LIM
    brute[k:k + 2000] = clear & in_range
print(f"brute force: {N:,} pairs in {time.time() - t0:.1f} s")

agree = np.mean(fast == brute)
print(f"\nV7: agreement {agree:.2%}; disagreements {int(np.sum(fast != brute))} of {N:,}  -> "
      f"{'PASS' if agree == 1 else 'FAIL'}")

print("\ngaps() on a short example (dt = 30 s):")
vis = np.array([True, True, False, False, False, True, False, True])
lengths, starts, ends = G.gaps(vis, 30.0)
print(f"  visibility {vis.astype(int)} -> gap lengths {lengths} s, starting at index {starts}")

# Results:
'''los(): 20,000 pairs in 6.3 ms, 15.7% in view
brute force: 20,000 pairs in 4.6 s

V7: agreement 100.00%; disagreements 0 of 20,000  -> PASS

gaps() on a short example (dt = 30 s):
  visibility [1 1 0 0 0 1 0 1] -> gap lengths [90. 30.] s, starting at index [2 6]'''

