"""Feasible interventions, generated without model labels. Velocities are m/s."""
import numpy as np
from .. import agent
from .synthesis import committee
N = 24


def blocks(r, n=N, challenge=False):
    # Every block has two pairs of histories. Within a block only the continuation changes.
    out = np.zeros((n, 2, 2, 41))
    for i in range(n):
        m = int(r.choice([10, 14, 18, 22] if not challenge else [11, 15, 19, 21]))
        k = 40 - m
        u = r.uniform(0.39, 0.81) if i % 2 else 0.6
        x = 0.48 if i % 2 == 0 else 0.5 * u + 0.18
        base = np.minimum(np.arange(41) / 4, 1.0) * u
        center = (x - agent.area(base)) / 0.02 / (k - 5)
        base[5:k] += center
        a = r.uniform(0.2, 0.58)
        axis = np.arange(1, k - 4) / (k - 4)
        f = 2 * np.pi * axis
        wave = a * (np.sin(f) + r.uniform(-0.44, 0.44) * np.sin(2 * f) + r.uniform(-0.21, 0.21) * np.sin(3 * f))
        margin = min(base[5], 1.6 - base[5])
        wave *= min(1.0, 0.97 * margin / abs(wave).max())
        if r.random() < 0.5:
            wave *= -1
        out[i] = base
        out[i, :, :, 5:k] += np.stack([wave, -wave])
        j = np.arange(1, m - 1)
        w = 2 * np.pi * j / (m - 1)
        amp = r.uniform(0.53, 0.99) * min(u, 1.6 - u)
        if challenge:
            motion = np.sign(np.sin(w)) * np.abs(np.sin(w)) ** 0.61
        else:
            motion = np.sin(w * int(r.choice([1, 1, 2]))) + 0.18 * np.sin(3 * w) * r.uniform(-1.0, 1.0)
        motion -= motion.mean()
        out[i, 1, :, k + 1:39] += amp * motion / abs(motion).max()
    assert out.min() >= -1e-11 and out.max() <= 1.60000001
    assert np.max(abs(np.ptp(agent.area(out).reshape(n, 4), axis=1))) < 1e-12
    assert np.max(abs(agent.diffs(agent.features(out))[:, 0] - agent.diffs(agent.features(out))[:, 1])) < 1e-12
    return out


def bank(r):
    a = blocks(r)
    k = 2 * N
    u = r.uniform(0.39, 0.81, k)
    x = 0.5 * u + 0.18
    b = agent.family(r, 2 * k, np.repeat(x, 2), np.repeat(u, 2)).reshape(N, 2, 2, 41)
    c = agent.pairs(r, 2 * N).reshape(N, 2, 2, 41)
    return np.concatenate((a, b, c))


def normalize(x):
    return x / (np.max(x) + 1e-10)


def propose(pool, x0, y0, base, measure, policy, seed):
    r = np.random.default_rng(seed)
    n = len(pool)
    v = pool.reshape(-1, 2, 41)
    z = agent.diffs(agent.features(v))
    G = agent.gram(z, z)
    diag = G.diagonal().copy()
    exposure = np.mean(np.abs(np.diff(pool[:N, 1, 0] - pool[:N, 0, 0], axis=1)), axis=1)
    design = normalize(diag.reshape(-1, 2).mean(1)[:N]) + 0.25 * normalize(exposure)
    ids = []
    labels = []
    diagnostics = []
    forecast = base(v).reshape(n, 2)
    assert np.max(abs(forecast[:N, 0] - forecast[:N, 1])) < 1e-07
    choices = []
    for step in range(4):
        if ids:
            u = np.array(ids)
            cross = G[:, u]
            var = diag - (cross @ np.linalg.inv(G[np.ix_(u, u)] + np.eye(len(u)) * 0.12) * cross).sum(1)
        else:
            var = diag
        diversity = normalize(var.reshape(-1, 2).mean(1).clip(min=0))
        if policy == 'random':
            score = r.random(n)
        elif policy == 'fixed':
            score = diversity
            if step == 0:
                score[:N] = design
        else:
            prior = np.concatenate((x0, v[ids]))
            y = np.r_[y0, labels]
            score = diversity.copy()
            if len(y):
                p = committee(prior, y, v).reshape(-1, n, 2)
                ability = np.sqrt(np.mean((p[:, :N, 0] - p[:, :N, 1]) ** 2, axis=0))
                dis = np.sqrt(np.mean(np.var(p, axis=0), axis=1))
                if step == 0 and policy != 'ordinary':
                    score[:N] = 0.16 * design + 0.84 * normalize(ability)
                else:
                    score = 0.42 * diversity + 0.58 * normalize(dis)
                    score[:N] += 0.17 * normalize(ability)
            elif step == 0:
                score[:N] = design
        if policy == 'ordinary':
            score[:N] = -np.inf
        elif step == 0:
            score[N:] = -np.inf
        score[choices] = -np.inf
        j = int(np.argmax(score))
        assert j not in choices
        choices.append(j)
        obs = measure(j)
        labels.extend(obs)
        ids.extend([j * 2, j * 2 + 1])
        # Innovations are scored before any proposal gets access to independent review.
        surprise = np.max(abs(obs - forecast[j])) / (np.sqrt(2.0) * 0.35)
        interaction = abs(obs[0] - obs[1]) / 0.7 if j < N else 0.0
        diagnostics.append([float(surprise), float(interaction)])
    dev = np.array(diagnostics)
    alert = bool(dev[:, 1].max() > 3.5 or dev[:, 0].max() > 3.5)
    return (np.concatenate([x0, v[ids]]), np.r_[y0, labels], choices, diagnostics, alert)
