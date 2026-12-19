"""Feasible command histories and matched contrasts for the experiment policy."""
from itertools import combinations
import numpy as np
from ..guarded.channels import design
from ..guarded.situations import admissible


def diff(y):
    return y[..., 0] - y[..., 1]


def code(x):
    return x @ np.array([64, 16, 4, 1])


def new_plan(seed, pool):
    v, b, r = admissible(seed, pool)
    order = design(b)
    x = b[order]
    words = np.concatenate([b, r]).reshape(-1, 4)
    ids = code(words)
    available = np.zeros(256, bool)
    available[ids] = True
    allwords = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    mm = []
    for j in range(16):
        choices = np.flatnonzero(available[j::16]) * 16 + j
        mm.extend(combinations(choices, 2))
    ee = []
    for pre in range(16):
        for a, b0 in combinations(range(4), 2):
            for c, d in combinations(range(4), 2):
                row = 16 * pre + np.array([4 * a + c, 4 * a + d, 4 * b0 + c, 4 * b0 + d])
                if available[row].all():
                    ee.append(row)
    if len(mm) < 6 or len(ee) < 3:
        raise ValueError('Insufficient matched histories for this seed')
    used = code(x[:20]).flatten()

    def penalty(ids):
        return np.isin(ids, used).sum(-1)
    m = np.array(mm)
    e = np.array(ee)
    anchors = x[:8, 0].reshape(4, 2, 4)
    setup = dict(v=v, x=x, normal=r, words=allwords, m=m, e=e, pm=penalty(m), pe=penalty(e), anchor=anchors)
    setup['bank'] = np.vstack([b, r])
    return setup
