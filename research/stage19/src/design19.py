"""Choose a batch by expected reduction of integrated prediction variance.

Two small linear surrogates share the supplied pool. The first uses action
features conditioned on all previous commands in this encounter. The second
represents uncertainty as deviations among the current predictive hypotheses
weighted by their validation risks. Those hypotheses already saw the past
observations, so the second surrogate starts at unit precision.

For feature rows X_j of trajectory j, H_j = X_j.T @ X_j. If the current
coefficient precision is P, the variance averaged over a pool with mean Gram
matrix G is proportional to trace(inv(P) @ G). A paid trajectory would change
P to P + H_j. We compute this reduction for every remaining option and apply
the winning precision update before choosing the next option in this batch.
This is an experimental-design heuristic. No hypothetical reading is passed
to the learner, and gains are not calibrated estimates of absolute error.
"""
import numpy as np


def _features(u):
    # Smooth memory and lag features vanish at reset.
    a, b = u.transpose(2, 0, 1)
    lag = np.zeros_like(u)
    lag[:, 1:] = u[:, :-1]
    trace = np.zeros_like(u)
    for t in range(1, u.shape[1]):
        trace[:, t] = .72 * trace[:, t - 1] + .5 * lag[:, t]
    basic = np.stack([np.ones_like(a), a, b, a*a, b*b, a*b], axis=-1)
    return np.concatenate([basic, lag, trace, lag*u, trace*u], axis=-1)


def _gram(x):
    return x.swapaxes(-1, -2) @ x


def _committee(predictions, risk):
    # Suppress poor validation fits, then soften rare runaway rollouts.
    gap = risk - risk.min()
    temp = max(.02, .25 * abs(risk.min()), .3 * np.median(gap))
    w = np.exp(-np.minimum(60., gap / temp))
    w /= w.sum()
    z = predictions.reshape(len(w), len(predictions[0]), -1).transpose(1, 2, 0)
    z = z - (z @ w)[..., None]
    typical = np.median(np.sqrt((z*z @ w).mean(axis=1)))
    limit = max(.01, 3. * typical)
    z = limit * np.tanh(z / limit)
    z -= (z @ w)[..., None]
    h = _gram(z * np.sqrt(w)) / z.shape[1]
    scale = float(h.trace(axis1=1, axis2=2).mean())
    # Flat committees defer to action coverage. Large absolute disagreement
    # alone cannot assign arbitrarily high priority to a single experiment.
    signal = np.sqrt(scale)
    share = .40 * signal / (signal + .015 + .1 * abs(risk.min()))
    return h / max(scale, 1.e-10), w, float(share)


def _gains(h, precision):
    target = h.mean(axis=0)
    prior = np.sum(np.linalg.inv(precision) * target)
    if prior <= 1.e-12:
        return np.zeros(len(h))
    after = (np.linalg.inv(precision + h) * target).sum(axis=(1, 2))
    return np.clip(1. - after / prior, 0., 1.)


def choose(pool, past_u, predictions, risk, count):
    """Return unique pool indices and JSON-friendly design diagnostics.

    Inputs are (N,T,2), (n,T,2), (M,N,T,d), (M,), and a batch size.
    Fractions record predicted reductions relative to the current variance.
    Candidate scores saturate at large relative gain. Equal scores choose
    the lowest remaining index. No simulator, task identifier or RNG is used.
    """
    pool, past, pred, risk = (np.asarray(x, dtype=float)
                             for x in (pool, past_u, predictions, risk))
    n, t, d = pool.shape
    if past.size == 0:
        past = np.empty((0, t, d))
    if (d != 2 or not n or not t or past.shape[1:] != (t, d) or
            risk.ndim != 1 or not len(risk) or not 0 <= count <= n or
            pred.ndim != 4 or pred.shape[:3] != (len(risk), n, t)):
        raise ValueError("Inconsistent candidate, history or committee dimensions")
    if not all(np.isfinite(x).all() for x in (pool, past, pred, risk)):
        raise ValueError("Design input is not finite")
    x = _features(pool)
    normal = np.maximum(.20, np.sqrt((x*x).mean(axis=(0, 1))))
    ha = _gram(x / normal)
    pa = 4. * np.eye(ha.shape[-1]) + _gram(_features(past) / normal).sum(axis=0)
    hm, weights, share = _committee(pred, risk)
    pm = .55 * np.eye(len(weights))
    selected, steps = [], []
    mask = np.ones(n, dtype=bool)
    for _ in range(count):
        cover = _gains(ha, pa)
        info = _gains(hm, pm)
        score = np.zeros(n)
        for z, weight in ((cover, 1. - share), (info, share)):
            score += weight * np.tanh(z / max(1.e-10, z[mask].mean()))
        indices = np.flatnonzero(mask)
        pos = int(indices[score[indices].argmax()])
        steps.append(dict(index=pos, score=float(score[pos]),
                          coverage=float(cover[pos]), disagreement=float(info[pos]),
                          remaining=int(len(indices)), mean_score=float(score[indices].mean()),
                          coverage_choice=int(indices[cover[indices].argmax()]),
                          disagreement_choice=int(indices[info[indices].argmax()])))
        selected.append(pos)
        mask[pos] = False
        pa += ha[pos]
        pm += hm[pos]
    return selected, dict(weights=weights.tolist(), share=share, steps=steps)
