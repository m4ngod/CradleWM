"""Exploratory extension after A/B. Expand the local state with one delay, or keep the old basis."""
import numpy as np
from .. import agent, compact
from . import synthesis as syn


def feature(v):
    s = 0.5 * (v[..., 1:] + v[..., :-1])
    a = np.diff(v, axis=-1)
    x = np.stack([s - 0.6, a, np.abs(a), np.maximum(s - 0.6, 0)], -1)
    return x[:, 0] - x[:, 1]


def lag_kernel(rules):
    # h_t = (1-k)h_{t-1}+m(h_{t-1}-h_{t-2})+w.f_t ; 0<m<1, 0<k<1.
    # No external frequency or state is provided.
    k, m = rules.T
    w = np.zeros((len(k), 41))
    w[:, 39] = 1.0
    for i in range(38, -1, -1):
        w[:, i] = (1.0 - k + m) * w[:, i + 1] - m * w[:, i + 2]
    return w[:, :40]


def lag_cost(x, y, props):
    kernels = lag_kernel(props)
    raw = np.einsum('ct,ntk->cnk', kernels, x, optimize=True)
    profiles = []
    for d in [2, 4]:
        v = raw[:, :, :d]
        vt = v.transpose(0, 2, 1)
        reg = np.diag([0.001, 0.0002, 0.004, 0.004][:d])
        op = np.linalg.inv(vt @ v + reg) @ vt
        b = op @ y
        e = (y - (v @ b[..., None])[..., 0]) / np.maximum(1e-09, 1.0 - (v * op.transpose(0, 2, 1)).sum(-1))
        cost = (np.mean(e ** 2, 1) + 0.25) * (1.1 + 0.04 * (d - 2)) - 0.25
        profiles.append((cost, np.pad(b, ((0, 0), (0, 4 - d)))))
    idx = (profiles[0][0] > profiles[1][0]).astype(int)
    return tuple((np.stack(items)[idx, np.arange(len(idx))] for items in zip(*profiles)))


def lag(x, y, v):
    f = feature(x)
    props = np.array([(k, m) for k in np.geomspace(0.002, 0.9, 61) for m in [0.18, 0.42, 0.6, 0.7, 0.78, 0.84, 0.89, 0.93, 0.96, 0.985]])
    for step in (0.04, 0.014, 0.004):
        loss, _ = lag_cost(f, y, props)
        keep = props[np.argsort(loss)[:8]]
        props = np.concatenate([keep * [np.exp(s * step), 1.0] + [0.0, u * step] for s in [-1.0, 0.0, 1.0] for u in [-1.0, 0.0, 1.0]])
        props = np.unique(np.clip(props, 0.0001, 0.999), axis=0)
    loss, b = lag_cost(f, y, props)
    k = int(np.argmin(loss))
    pred = feature(v) @ b[k] @ lag_kernel(props[k:k + 1])[0]
    return (float(loss[k]), pred, props[k].tolist() + b[k].tolist())


def compete(x, y, v):
    m, _, _ = syn.grow(x, y)
    single = syn.predict(syn.inputs(v), [m])[0]
    old = compact.pick(x, y)
    if old['small']:
        pr = compact.score_one(old, v)
        orig = pr[:, 0] - pr[:, 1]
        old_cost = old['scalar_cv']
    else:
        orig = agent.predict(agent.fit(x, y), v)[0]
        old_cost = old['era_cv']
    lagloss, two, formula = lag(x, y, v)
    costs = [float(old_cost), float(m[0]), lagloss]
    cand = [orig, single, two]
    j = int(np.argmin(costs))
    log = dict(costs=costs, choice=j, lag=formula, scalar=syn.as_dict(m))
    return (cand[j], cand[int(costs[1] < costs[0])], cand, log)


def allocate(pool, x, y, incumbent, read, policy, seed):
    # For 'free' any block is eligible at every step, including the first one.
    from .actions import N, normalize
    rng = np.random.default_rng(seed)
    n = len(pool)
    v = pool.reshape(-1, 2, 41)
    xhat = incumbent(v).reshape(n, 2)
    z = agent.diffs(agent.features(v))
    G = agent.gram(z, z)
    diag = G.diagonal()
    ids = []
    picks = []
    values = []
    flags = []
    for step in range(4):
        if ids:
            K = G[:, ids]
            var = diag - (K @ np.linalg.inv(G[np.ix_(ids, ids)] + np.eye(len(ids)) * 0.12) * K).sum(1)
        else:
            var = diag
        score = normalize(var.reshape(n, 2).mean(-1).clip(min=0))
        if policy == 'random':
            score = rng.random(n)
        elif policy in ('free', 'ordinary') and len(y) + len(values) >= 4:
            paths = np.concatenate([x, v[ids]])
            measured = np.r_[y, values]
            com = syn.committee(paths, measured, v)
            _, two, _ = lag(paths, measured, v)
            preds = np.concatenate([com, two[None], xhat.reshape(1, -1)]).reshape(-1, n, 2)
            disagreement = np.sqrt(preds.var(0).mean(-1))
            projected = np.sqrt(np.mean((preds[:, :N, 0] - preds[:, :N, 1]) ** 2, 0))
            score = 0.45 * score + 0.55 * normalize(disagreement)
            score[:N] += 0.43 * normalize(projected) * min(1.0, float(projected.max()) / 2.45) / (1.0 + sum((j < N for j in picks)))
        if policy == 'ordinary':
            score[:N] = -np.inf
        score[picks] = -np.inf
        j = int(score.argmax())
        obs = read(j)
        values.extend(obs)
        picks.append(j)
        ids.extend([2 * j, 2 * j + 1])
        flags.append([float(max(abs(obs - xhat[j])) / (np.sqrt(2.0) * 0.35)), float(abs(obs[0] - obs[1]) / 0.7) if j < N else 0.0])
    info = dict(choices=picks, diagnostics=flags, alarm=bool(np.max(flags) > 3.5))
    return (np.concatenate([x, v[ids]]), np.r_[y, values], info)


def initiate(old_review, current):
    """A cost-sensitive option. Old challenges can initiate a new investigation, never fit it."""
    if old_review.decision is None:
        return False
    residual = np.asarray(old_review.observed) - current
    return bool(residual @ residual > 13.3 * (2.0 * 0.35 ** 2))
