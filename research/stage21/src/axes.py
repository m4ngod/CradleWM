"""Low-cost two-axis search for stored magnitude and signed-load interactions.

Both input coordinates have independent filters, switches and decays. A tied
update competes with independently chosen updates. Only the observed noisy
transitions enter this proposal score. The caller handles validation and use.
"""
import numpy as np
from induce import last, run_batch, unpack


def _grid():
    # Pole, magnitude at onset, release fraction, persistence of the new state.
    p, on, ratio, tail = [x.ravel() for x in np.meshgrid(
        [0., .19, .34, .47, .54, .58, .62, .66, .70, .75, .82, .9],
        [.19, .32, .46, .59, .70, .81, .93, 1.07, 1.26, 1.56],
        [.1, .35, .62, .9], [0., .28, .47, .64, .79], indexing="ij")]
    z = np.zeros_like(p)
    return np.column_stack([z, p, z + 1., on, on * ratio, z - 1., z, tail])


_GRID = _grid()


def _axes(u, par):
    pools = []
    for theta in (0., np.pi / 2):
        q = par.copy()
        q[:, 0] = theta
        h, level = run_batch(u, q, [])
        features = np.stack([h, level, abs(level), level * h], axis=-1)
        pools.append(features.reshape(-1, len(q), 4).transpose(1, 0, 2).copy())
    return pools


def infer(r, u, y):
    """Return two serializable nodes in the standard induce format."""
    v = np.asarray(y, dtype=float) - np.mean(r, axis=0)
    u = np.asarray(u, dtype=float)
    target = v.reshape(-1, 5)
    base = np.column_stack([np.ones(len(target)), last(v).reshape(-1, 5),
                            u.reshape(-1, 2)])
    penalty = .068 if len(u) >= 6 else .26
    # Eliminate the common autoregressive and linear inputs via a Schur
    # complement. The marginal score is the reduction in penalized residual.
    mat = np.linalg.solve(base.T @ base + penalty * np.eye(base.shape[1]), base.T)
    residual = target - base @ (mat @ target)

    def quality(x):
        xt = x.transpose(0, 2, 1)
        g = xt @ residual
        gram = xt @ x - (xt @ base) @ (mat @ x)
        w = np.linalg.solve(gram + penalty * np.eye(x.shape[2]), g)
        return (w * g).sum(axis=(1, 2))

    left, right = _axes(u, _GRID)
    ql, qr = quality(left), quality(right)
    # Tied candidates share poles, thresholds and decay, not the input axis.
    same = np.argsort(-(ql + qr), kind="stable")[:48]
    i = np.argsort(-ql, kind="stable")[:8]
    j = np.argsort(-qr, kind="stable")[:8]
    a, b = np.r_[same, np.repeat(i, len(j))], np.r_[same, np.tile(j, len(i))]
    scores = quality(np.concatenate([left[a], right[b]], axis=2))
    # Penalize four extra parameters for independent updates. Use the common
    # candidate if either family fits all observations exactly.
    error = np.maximum(0., (target * residual).sum() - scores)
    error[len(same):] *= 1. + 8. / len(target)
    winner = int(np.argmin(error))
    first, second = _GRID[[a[winner], b[winner]]]
    second[0] = np.pi / 2
    return [unpack(first), unpack(second)]
