"""Fixed initial tests, optional diagnostic challenge and cost-sensitive stopping."""
import math
import numpy as np
from . import _projection as pj
from ..guarded.channels import SD
from ._commands import code, diff
from ._features import additional
from ._posterior import design_extra, fitted, locate, prepare, S


def setup(seed, pool):
    env = prepare(seed, pool)
    cfg = env['cfg']
    words = env['words']
    U = env['lookup']
    a, b, c, d = np.moveaxis((words[:, None, :] == words[None, :, :]).astype(float), -1, 0)
    G = a + b + c + d + 0.65 * (a * b + c * d) + 0.25 * b * c
    # A fixed scaffold lets us test model restrictions without pilot selection bias.
    # Select six varied prefix swaps and three rectangles, then ten general pairs.
    X = []
    seen = np.zeros(len(G), bool)

    def take(candidates, n):
        nonlocal G
        for _ in range(n):
            i = candidates[:, ::2]
            j = candidates[:, 1::2]
            var = np.diag(G)[i] + np.diag(G)[j] - 2 * G[i, j]
            k = (np.log(0.1 + var).mean(1) - 3 * seen[candidates].sum(1)).argmax()
            for u, w in candidates[k].reshape(-1, 2):
                v = G[u] - G[w]
                G -= np.outer(v, v) / (0.08 + v[u] - v[w])
                s = G[u] + G[w]
                G -= np.outer(s, s) / (0.8 + s[u] + s[w])
                seen[[u, w]] = True
                X.append([u, w])
    take(U[cfg['e']], 3)
    take(U[cfg['m']], 6)
    take(np.array(np.triu_indices(len(words), 1)).T, 10)
    x = words[np.array(X)]
    # Anchors are from four independently acquired pairs, fixed before reading any data.
    anchor = x[12:20, 0].reshape(4, 2, 4)
    env['first'] = np.vstack([x, anchor[:2]])
    env['anchor'] = anchor[2:]
    return env


def clean_tests(x, y):
    # When both endpoints appear stable, test the two restrictions on levels.
    a, b, c, d = x.reshape(-1, 4).T
    I = np.eye(4)
    old = np.eye(16)[4 * a + b]
    recent = np.eye(16)[4 * c + d]
    f, r = pj._project(np.hstack([old, recent]))
    z = (y.ravel() - y.mean()) / SD
    tests = []
    for A in (recent, np.hstack([old, I[c], I[d]])):
        H, rank = pj._project(A)
        t = (f - H) @ z
        tests.append(t @ t / pj._cut(r - rank))
    return tests


def initial(env, y):
    # Detector assumes older-prefix + recent-pair for the first two tests only.
    x = env['first'][:22]
    o = np.sum((y[22:24].ravel() - y[12:16, 0]) ** 2) / (2 * S)
    q = pj.stats(x, y[:22])[:2] if o > 12.2 else clean_tests(x, y[:22])
    return np.r_[q, o / 12.2]


def decide(env, r):
    # A second, direct test is useful near the decision boundary. It does not
    # require the two-block assumption. Previously used histories incur a reuse penalty.
    q = np.abs(np.log(r.clip(1e-09)))
    j = int(q.argmin())
    if q[j] > 0.84:
        return (3, None)
    if j == 2:
        return (j, env['anchor'])
    cfg = env['cfg']
    z = cfg['m'] if j == 0 else cfg['e']
    return (j, z)


def follow(env, r, state):
    j, z = decide(env, r)
    if j >= 2:
        return (j, z)
    m = state['mu']
    z = env['lookup'][z]
    L = np.array([1, -1]) if j == 0 else np.array([1, -1, -1, 1])
    current = locate(env, env['first']).ravel()
    score = np.abs(m[z] @ L)
    score = score / max(score.max(), 0.1) - 0.25 * np.isin(z, current).sum(1)
    idx = z[score.argmax()]
    if j == 0:
        second = score - 2 * np.isin(z, idx).sum(1)
        idx = np.r_[idx, z[second.argmax()]]
    return (j, env['words'][idx].reshape(2, 2, 4))


def revise(first, j, y, z):
    after = first.copy()
    if j == 3:
        return after
    if j == 0:
        v = np.sum(diff(z) ** 2) / (2 * S) / 5.992
    elif j == 1:
        v = np.diff(diff(z))[0] ** 2 / (4 * S) / 3.842
    else:
        v = np.sum((z.ravel() - y[16:20, 0]) ** 2) / (2 * S) / 9.489
    after[j] = 0.4 * first[j] + 0.6 * v if j < 2 else (first[j] * 12.2 + v * 9.489) / 18.7
    return after


def value(state, g):
    # Drop in posterior RMS uncertainty per additional experiment, relative to
    # RMS signal on admissible histories. No held-out query features or labels.
    rms = np.sqrt(np.mean(state['mu'] ** 2) + g[0, 0] + S)
    return float((math.sqrt(max(0.0, g[0, 0])) - math.sqrt(max(0.0, g[-1, 1]))) / len(g) / rms)


def control(env, read, price):
    x = env['first'].copy()
    y = read(x)
    s = fitted(env, x, y)
    first = initial(env, y)
    updated = first.copy()
    j, probe = follow(env, first, s)
    log = []
    for step in range(2):
        check = step == 0 and j < 3
        extra, g = design_extra(env, x, s, 4)
        worth = value(s, g)
        go = check or worth > price
        log.append((len(x), worth, go))
        if not go:
            break
        if check:
            extra = np.vstack([probe, extra[:2]])
        a = read(extra)
        if check:
            updated = revise(first, j, y, a[:2])
            if j == 2 and (updated[2] > 1) != (first[2] > 1):
                updated[:2] = pj.stats(x[:22], y[:22])[:2] if updated[2] > 1 else clean_tests(x[:22], y[:22])
        x = np.vstack([x, extra])
        y = np.vstack([y, a])
        s = fitted(env, x, y)
    choice = next((i for i, row in enumerate(log) if not row[-1]), 2)
    return (x, s, dict(before=first, flags=updated > 1, target=j, choice=choice, log=log))


def open_env(seed, p):
    base = prepare(seed, p)
    env = {**base, 'K': np.vstack([base['K'], additional(base['v'], base['bank'])])}
    x = base['cfg']['x'][:22].copy()
    # Last four of the 22 coverage pairs replaced by two diverse interaction rectangles.
    z = base['cfg']['e']
    seen = code(x[:18]).ravel()
    taken = []
    for i in range(2):
        use = np.isin(z, seen).sum(1) + 5 * np.isin(z // 16, np.array(taken)).sum(1)
        k = use.argmin()
        taken.append(int(z[k, 0] // 16))
        x[18 + 2 * i:20 + 2 * i] = base['cfg']['words'][z[k]].reshape(2, 2, 4)
        seen = np.r_[seen, z[k]]
    anchors = x[12:20, 0].reshape(4, 2, 4)
    revised = {**env, 'first': np.vstack([x, anchors[:2]]), 'anchor': anchors[2:]}
    revised['expanded'] = True
    return revised
