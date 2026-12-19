"""Generator-informed diagnostic reference, usable on any fixed set of pairs.

The controlled response is an arbitrary function of the first two symbols
plus an arbitrary function of the last two. M and E use paired differences
to eliminate pair-common offsets. O uses endpoint residuals and is calibrated
only under this response family. The three thresholds jointly control a
single fixed-look false-alarm probability under independent N(0, .35^2)
side noise. Adaptive selection or repeated looks need separate calibration.
The return value zero for a zero-rank test means no usable contrast.
"""
from functools import lru_cache
import math

import numpy as np

from ..guarded.channels import SD
TAIL = .05 / 3


def _survival(df, value):
    # Q(a+1,z) = Q(a,z) + exp(-z) z^a / Gamma(a+1), a=df/2.
    z = value / 2.
    if z <= 0.:
        return 1.
    a = .5 if df % 2 else 1.
    prob = math.erfc(math.sqrt(z)) if a == .5 else math.exp(-z)
    while a < df / 2.:
        prob += math.exp(a * math.log(z) - z - math.lgamma(a + 1.))
        a += 1.
    return prob


@lru_cache(maxsize=256)
def _cut(df):
    if df == 0:
        return math.inf
    lo, hi = 0., float(df)
    while _survival(df, hi) > TAIL:
        hi *= 2.
    for _ in range(55):
        mid = .5 * (lo + hi)
        if _survival(df, mid) > TAIL:
            lo = mid
        else:
            hi = mid
    return hi


def _project(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(s > 1.e-9))
    q = u[:, :rank]
    return q @ q.T, rank


@lru_cache(maxsize=256)
def _operators(raw):
    a, b, c, d = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4).T
    old = np.eye(16)[4*a+b]
    recent = np.eye(16)[4*c+d]
    additive = np.hstack((np.eye(4)[c], np.eye(4)[d]))
    full = np.hstack((old, recent))

    def paired(matrix):
        return _project(matrix[::2] - matrix[1::2])

    pf, r = paired(full)
    pm, rm = paired(recent)
    pe, re = paired(np.hstack((old, additive)))
    # The columns of each one-hot block already span the constant.
    po, ro = _project(full)
    df = (r - rm, r - re, len(a) - ro)
    assert min(df) >= 0
    return pf - pm, pf - pe, np.eye(len(a)) - po, df


def stats(x, y):
    """Return M, E, O squared projection statistics divided by fixed cutoffs."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    if (x.ndim != 3 or x.shape[1:] != (2, 4) or len(x) < 1
            or not np.isin(x, [0, 1, 2, 3]).all()
            or y.shape != x.shape[:2] or not np.isfinite(y).all()):
        raise ValueError("Expected n pairs of four symbols and n finite reading pairs")
    pm, pe, po, df = _operators(x.astype(np.uint8, copy=False).tobytes())
    delta = (y[:, 0] - y[:, 1]) / (math.sqrt(2.) * SD)
    centered = (y.ravel() - y.mean()) / SD
    vec = (pm @ delta, pe @ delta, po @ centered)
    return np.array([v @ v / _cut(n) for v, n in zip(vec, df)])
