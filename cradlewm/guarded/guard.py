"""Protect contrasts against spurious coupling between action and the pair-common reading."""
import numpy as np
from .channels import Bank, design, SD
from .situations import motor, admissible


def audit(d, j, truth, kind='all'):
    # Conditional on frozen proposals and the true differences, randomness in
    # the observed squared-error gain is Gaussian with known variance.
    diff = j - d
    if kind == 'top':
        idx = np.argsort(-abs(diff))[:4]
    elif kind == 'first':
        idx = np.arange(4)
    elif kind == 'all':
        idx = np.arange(8)
    else:
        raise ValueError(kind)
    v = diff[idx]
    gain = float(v @ (2 * (truth[idx] - d[idx]) - v))
    se = float(2 * np.sqrt(2) * SD * np.linalg.norm(v))
    return (bool(gain < -1.645 * se), gain, se)


def acquire(measure, *, seed=190079, pool=0, mode='guard'):
    """Scalar callback with reset between paths. The same object must persist for each call.
    Returns a callable for 4, 6 or 8 letter histories, and a record. No physical driver.
    """
    if mode not in ('guard', 'joint', 'delta'):
        raise ValueError(mode)
    v, b, r = admissible(seed, pool)
    x = b[design(b)]

    def read(w):
        obs = np.array([[measure(s.copy()) for s in pair] for pair in motor(v, w)])
        if obs.dtype.kind not in 'fiu' or obs.shape != (len(w), 2) or (not np.isfinite(obs).all()):
            raise ValueError('invalid measurement')
        return obs.astype(float)
    y = read(x)
    meta = dict(calls=48, gestures=v.copy(), mode=mode)
    if mode == 'guard':
        old, diag = Bank(v, x, [r]).solve(y)
        obs = read(r)
        fallback, g, s = audit(old['delta'], old['joint'], obs[:, 0] - obs[:, 1])
        meta.update(calls=64, fallback=fallback, review_gain=g, sensor_se=s, support_estimate=diag)
        x = np.concatenate([x, r])
        y = np.concatenate([y, obs])
        mode = 'delta' if fallback else 'joint'
    meta['used'] = mode

    def predict(pairs):
        z = np.asarray(pairs)
        if z.ndim == 2:
            z = z[None]
        if z.ndim != 3 or z.shape[1] != 2 or (not len(z)) or (z.shape[2] not in (4, 6, 8)) or (z.dtype.kind not in 'iu') or np.any(z < 0) or np.any(z > 3):
            raise ValueError('integer pairs expected, shape (Q,2,L), L=4,6,8')
        return Bank(v, x, [z]).solve(y)[0][mode]
    return (predict, meta)
