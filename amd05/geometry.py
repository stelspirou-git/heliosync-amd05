# Line of sight between two satellites and gaps in a visibility time series (Section 4.7).
import numpy as np
from .constants import R_GRAZ, D_LIM


def los(rI, rC, r_graz=R_GRAZ, d_lim=D_LIM):
# True where the straight line from rC to rI clears the grazing sphere and the range is within d_lim.

#  rI, rC: arrays of positions (km) whose last axis is x, y, z; any matching leading shape.
#  The closest point of the segment to Earth's centre is rC + s*(rI - rC), with
#  s = clamp(-rC.(rI - rC) / |rI - rC|^2, 0, 1).
    d = rI - rC                                               # vector from customer to infrastructure
    dd = np.einsum("...k,...k->...", d, d)                    # |d|^2 (dot product over the last axis)
    s = np.clip(-np.einsum("...k,...k->...", rC, d) / dd, 0.0, 1.0)   # closest point, kept on the segment
    p = rC + s[..., None] * d                                 # that closest point
    dmin2 = np.einsum("...k,...k->...", p, p)                 # its distance^2 from Earth's centre
    return (dmin2 > r_graz ** 2) & (dd <= d_lim ** 2)         # clears 100 km altitude and within 6,000 km


def gaps(vis, dt):
# Gaps in a visibility series sampled every dt seconds: (lengths in s, start indices, end indices).
# A gap is a run of False; it starts at index `start` and the link returns at index `end`.

    v = np.concatenate([[True], vis, [True]]).astype(int)    # pad so gaps at either end are closed
    step = np.diff(v)                                         # -1 where visibility is lost, +1 where it returns
    starts = np.where(step == -1)[0]
    ends = np.where(step == 1)[0]
    return (ends - starts) * dt, starts, ends


