"""Kernel and shared-drift uncertainty for active experiment design."""
import numpy as np
from ..guarded.channels import SD, contrasts
from ._commands import code, new_plan
from ._features import additional, grams

S = SD ** 2


def posterior(K, ids, y):
    # Marginal likelihood with a small scale grid relative to the observed contrast energy.
    # First screen using a paired likelihood and a clean-sensor likelihood.
    n = len(y)
    ii = ids.ravel()
    T = contrasts(n)
    G = K[:, ii[:, None], ii[None, :]]
    G = T @ G @ T.T
    a = T @ (y.ravel() - y.mean())
    amp = max(float(np.mean(a[:n] ** 2) - S), 0.05)

    def fit(g, t, scale, drift):
        V = g * scale
        diagonal = np.arange(len(t))
        V[..., diagonal, diagonal] += S
        V[..., diagonal[n:], diagonal[n:]] += 2 * drift
        L = np.linalg.cholesky(V)
        u = np.linalg.solve(L, np.broadcast_to(t[:, None], (len(L), len(t), 1)))
        ll = -np.log(L.diagonal(axis1=-1, axis2=-2)).sum(-1) - 0.5 * (u ** 2).sum((-2, -1))
        return (ll, L, u)
    ld = fit(G[:, :n, :n], a[:n], amp, 0.0)[0]
    lj = fit(G, a, amp, 0.0)[0]
    top = np.union1d(np.argsort(-ld)[:7], np.argsort(-lj)[:7])
    tau = np.array([0.0, 0.55, 2.5, 10.0, 50.0]) ** 2
    h = np.array([0.22, 1.0, 4.5]) * amp
    # For every retained kernel, test multiple signal and drift variances.
    j, si, di = np.indices((len(top), len(h), len(tau))).reshape(3, -1)
    scale = h[si]
    drift = tau[di]
    idx = top[j]
    ll, L, u = fit(G[idx], a, scale[:, None, None], drift[:, None])
    ll -= 0.45 * (si != 1)
    keep = np.argsort(-ll)[:10]
    w = np.exp(ll[keep] - ll.max())
    w /= w.sum()
    keep = keep[w > 1e-05]
    w = w[:len(keep)]
    w /= w.sum()
    C = []
    mu = []
    A = []
    for t in keep:
        B = K[idx[t]][:, ii] @ T.T
        factor = scale[t] * np.linalg.solve(L[t], B.T).T
        m = (factor @ u[t]).ravel()
        A.append(scale[t] * (T.T @ np.linalg.solve(L[t].T, u[t])).ravel())
        C.append(scale[t] * K[idx[t]] - factor @ factor.T)
        mu.append(m)
    mu = np.array(mu)
    mean = w @ mu
    cov = np.einsum('i,ijk->jk', w, np.array(C)) + (mu - mean).T @ (w[:, None] * (mu - mean))
    return dict(mu=mean, cov=cov, tau=float(w @ drift[keep]), idx=idx[keep], coef=w[:, None] * np.array(A), ii=ii)


def forecast(Kq, state):
    k = Kq[state['idx']][:, :, state['ii']]
    return np.einsum('bqi,bi->q', k[:, ::2] - k[:, 1::2], state['coef'])


def prepare(seed, pool):
    cfg = new_plan(seed, pool)
    v = cfg['v']
    bank = cfg['bank']
    words = bank.reshape(-1, 4)
    lookup = np.full(256, -1)
    lookup[code(words)] = np.arange(len(words))
    names, K = grams(v, bank)
    return dict(cfg=cfg, v=v, words=words, lookup=lookup, bank=bank, names=names, K=K)


def locate(env, x):
    ids = env['lookup'][code(x)]
    assert ids.min() >= 0
    return ids


def fitted(env, x, y):
    return posterior(env['K'], locate(env, x), y)


def queries(env, qs):
    names, k = grams(env['v'], env['bank'], qs)
    assert names == env['names'] and np.allclose(env['K'][:len(k)], k[:, :len(env['words'])])
    offset = len(env['words'])
    rows = k[:, offset:]
    if env.get('expanded'):
        extra = additional(env['v'], env['bank'], qs)
        rows = np.vstack([rows, extra[:, offset:]])
    return rows


def gain_matrix(C, tau):
    # Exact reduction of average latent variance under a Gaussian moment approximation.
    # Both sensor channels condition the covariance, with common uncertainty on the mean.
    d = np.diag(C) + S + tau
    b = C + tau
    W = C @ C
    e = np.diag(W)
    det = d[:, None] * d[None, :] - b * b
    g = (e[:, None] * d[None, :] + d[:, None] * e[None, :] - 2 * b * W) / det.clip(1e-10)
    np.fill_diagonal(g, 0.0)
    return g / len(C)


def update(C, ij, tau):
    A = C[:, ij]
    cov = A[ij, :] + S * np.eye(2) + tau
    return C - A @ np.linalg.solve(cov, A.T)


def design_extra(env, x, state, n):
    C = state['cov'].copy()
    used = np.zeros(len(C), bool)
    used[locate(env, x)] = True
    ids = []
    value = []
    tau = state['tau']
    for j in range(n):
        g = gain_matrix(C, tau)
        g[used, :] = -np.inf
        g[:, used] = -np.inf
        u = np.array(np.unravel_index(g.argmax(), g.shape))
        assert u[0] != u[1]
        used[u] = True
        before = np.diag(C).mean()
        C = update(C, u, tau)
        after = np.diag(C).mean()
        assert np.isclose(before - after, g[tuple(u)], atol=1e-07)
        ids.append(u)
        value.append([before, after])
    return (env['words'][np.array(ids)], np.array(value))
