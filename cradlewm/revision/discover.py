"""Second investigation on an already deployed 1.0 predictor."""
import numpy as np
from .. import agent, compact, decide
from .actions import propose
from . import synthesis as syn


def refit(x, y, test):
    c = compact.pick(x, y)
    if c['small']:
        a = compact.score_one(c, test)
        return a[:, 0] - a[:, 1]
    return agent.predict(agent.fit(x, y), test)[0]


def stage(pool, x0, y0, incumbent, measure, policy, seed):
    x, y, picks, diagnosis, alarm = propose(pool, x0, y0, incumbent, measure, policy, seed)
    # If the screen is silent, fit only for the shadow no-screen ablation.
    m, c, trace = syn.grow(x, y)
    assert len(x) in (8, 16) and np.isfinite(y).all()
    info = dict(ids=picks, alarm=alarm, tests=diagnosis, rule=syn.as_dict(m), trace=trace)

    def forecast(v):
        f = syn.inputs(v)
        return syn.predict(f, [m, c])
    return (x, y, info, forecast)


def revisit(incumbent, initial_paths, initial_labels, bank, read_block, challenge, read_review, rng_seed=1):
    """Optional live API. The caller holds the original accepted model and its original support.
    read_block(j) returns the two endpoint differences of bank[j]. read_review() returns
    the four independent challenge differences. A fresh path bank is required for each call.
    """
    historical = np.asarray(initial_paths, float).reshape(-1, 2, 41)
    labels = np.asarray(initial_labels, float)
    if historical.shape[0] not in (0, 8) or labels.shape != (len(historical),):
        raise ValueError('support')
    bank = np.asarray(bank, float)
    challenge = np.asarray(challenge, float)
    if not np.isfinite(labels).all():
        raise ValueError('nonfinite support labels')
    if np.shape(bank) != (72, 2, 2, 41) or np.shape(challenge) != (4, 2, 41):
        raise ValueError('design')
    paths = np.concatenate([historical, np.reshape(bank, (-1, 2, 41)), challenge])
    if len(np.unique(paths.reshape(-1, 41), axis=0)) != paths.size // 41:
        raise ValueError('repeated path')
    if not np.isfinite(paths).all() or np.any(abs(np.ptp(agent.area(paths), axis=1)) > 1e-09):
        raise ValueError('paths')
    if np.max(abs(paths[:, 0, -2:] - paths[:, 1, -2:])) > 1e-09:
        raise ValueError('release')

    def checked(j):
        z = np.asarray(read_block(j), float)
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError('two finite block contrasts required')
        return z
    x, y, info, f = stage(bank, historical, labels, incumbent, checked, 'active', rng_seed)
    b = incumbent(challenge)
    p = f(challenge)[0]
    check = decide(p, b, read_review(), triggered=info['alarm'])
    return ((lambda v: f(v)[0]) if check.accept else incumbent, check, info)
