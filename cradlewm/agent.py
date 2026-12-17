'Active paired design and low-order realization. SI paths, mm readout.'
import numpy as np
T = np.arange(41) * 0.02
SIG = 0.35


def area(v):
    return (v[..., 1:] + v[..., :-1]).sum(-1) * 0.01


# Smooth random paths, projected to the desired integral with endpoints fixed.
def family(r, n, x=0.48, u=0.6):
    u = np.broadcast_to(u, (n,))
    x = np.broadcast_to(x, (n,))
    k = np.arange(41)
    base = np.minimum(k / 5, 1)[None, :] * u[:, None]
    f = np.minimum(1, np.minimum(k / 5, (39 - k) / 5)).clip(0)
    base = base + ((x - area(base)) / area(f))[:, None] * f
    z = r.normal(size=(n, 10))
    waves = np.cos(np.pi * np.arange(1, 11)[:, None] * k / 40)
    z = z / np.arange(1, 11) ** r.uniform(0.1, 1.5, (n, 1))
    w = z @ waves * f
    w -= (area(w) / area(f))[:, None] * f
    limit = np.min(np.where(w >= 0, (1.55 - base) / np.maximum(w, 1e-12), base / np.maximum(-w, 1e-12)), 1)
    v = base + w * (limit * r.uniform(0.47, 0.998, n))[:, None]
    assert v.min() >= -1e-08 and v.max() <= 1.6 and (np.max(abs(area(v) - x)) < 1e-12)
    return v


def prep(r, n):
    x = r.uniform(0.447, 0.513, n * 8)
    u = r.uniform(0.55, 0.65, n * 8)
    return family(r, n * 8, x, u).reshape(n, 8, 41)


# Is a local affine approximation in visible state adequate? Not evidence of memory by itself.
def alarm(v, y):
    X = np.stack([np.ones_like(v[..., 0]), area(v) - 0.48, v[..., -1] - 0.6], -1)
    a = np.einsum('nt,ntp->np', y, np.linalg.pinv(X).transpose(0, 2, 1))
    z = ((y - np.einsum('ntp,np->nt', X, a)) / SIG) ** 2
    return (z.sum(1) > 15.09, z.sum(1))


def pairs(r, n):
    v = family(r, n * 2)
    return v.reshape(n, 2, 41)


# A continuous piecewise linear response surface. No square velocity or decay template.
def features(v):
    s = 0.5 * (v[..., 1:] + v[..., :-1])
    a = np.diff(v, axis=-1)
    return np.stack([s, *[np.maximum(0, s - t) * 0.72 for t in [0.32, 0.64, 0.96, 1.28]], abs(a) * 1.2], -1)


def quad(v):
    s = 0.5 * (v[..., 1:] + v[..., :-1])
    return np.stack([s, s * s], -1)


def diffs(F):
    return F[..., 0, :, :] - F[..., 1, :, :]


def matrix(x):
    return x.reshape(*x.shape[:-2], -1)
# Smoothness penalty on changes in the input response across consecutive lags.
D1 = np.diff(np.eye(40), axis=0)
D2 = np.diff(np.eye(40), axis=0, n=2)
C = np.linalg.inv(np.eye(40) + 16 * D1.T @ D1 + 32 * D2.T @ D2)


def smooth(X):
    return np.einsum('ij,...jk->...ik', C, X)


def gram(X, Y):
    return matrix(smooth(X)) @ matrix(Y).T


# disagreement between a flexible history model and a conservative alternative
def select(G, K, used, y):
    m = len(G)
    if not used:
        score = np.diag(G).copy()
    else:
        u = np.asarray(used)
        cross = G[:, u]
        inv = np.linalg.inv(G[np.ix_(u, u)] + np.eye(len(u)) * 0.12)
        var = np.maximum(0.0, np.diag(G) - (cross @ inv * cross).sum(1))
        pred = cross @ inv @ y
        alt = K[:, u] @ np.linalg.solve(K[np.ix_(u, u)] + np.eye(len(u)) * 0.12, y)
        a = (pred - alt) ** 2
        score = var / (var.max() + 1e-10) + 0.24 * a / (a.max() + 0.25)
    score[used] = -10000000000.0
    return int(np.argmax(score))


# leave one complete path pair out, one regularizer per table
def ridge(K, y, lams):
    U = K[None] + np.eye(len(K))[None] * np.asarray(lams)[:, None, None]
    inv = np.linalg.inv(U)
    co = inv @ y
    cv = (co / np.diagonal(inv, axis1=1, axis2=2)) ** 2
    j = np.argmin(cv.mean(1))
    return (co[j], float(lams[j]))


# Eigensystem realization from the empirical response. 40 Markov parameters.
# Constrain explosive finite-data extrapolations. Time constants are not given.
# Fit observable endpoint readout using only training contrasts.
def realization(W, X, y):
    Z = W[::-1]
    k = np.arange(20)
    hank = k[:, None] + k
    H = Z[hank].reshape(20, -1)
    H1 = Z[hank + 1].reshape(20, -1)
    U, s, V = np.linalg.svd(H, full_matrices=False)
    rank = int(1 + (s[1] > 0.19 * s[0]) + (s[2] > 0.19 * s[0]))
    q = np.sqrt(np.maximum(s[:rank], 1e-12))
    A = U[:, :rank].T @ H1 @ V[:rank].T / (q[None, :] * q[:, None])
    A = A / max(1, np.max(np.abs(np.linalg.eigvals(A))) / 0.998)
    B = V[:rank, :W.shape[-1]] * q[:, None]
    C0 = U[0, :rank] * q
    states = update(X, A, B)
    penalty = 0.08 * np.trace(states.T @ states) / rank + 1e-09
    read = np.linalg.solve(states.T @ states + np.eye(rank) * penalty, states.T @ y + penalty * C0)
    a = np.zeros((3, 3))
    b = np.zeros((3, len(W[0])))
    c = np.zeros(3)
    a[:rank, :rank] = A
    b[:rank] = B
    c[:rank] = read
    return (a, b, c, rank, s[:4])


def update(X, A, B):
    z = np.zeros((*X.shape[:-2], len(A)))
    for j in range(X.shape[-2]):
        z = z @ A.T + X[..., j, :] @ B.T
    return z


def fit(v, y):
    X = diffs(features(v))
    L = [0.01, 0.04, 0.16, 0.64, 2.56, 10.24]
    co, reg = ridge(gram(X, X), y, L)
    W = (matrix(smooth(X)).T @ co).reshape(40, -1)
    A, B, c, rank, sv = realization(W, X, y)
    raw = matrix(diffs(quad(v)))
    beta, ll = ridge(raw @ raw.T, y, L)
    return dict(A=A, B=B, c=c, rank=rank, singular=sv, reg=reg, W=W, full_lag=beta @ raw)


def predict(model, v):
    X = features(v)
    z = update(X, model['A'], model['B'])
    score = z @ model['c']
    raw = score[..., 0] - score[..., 1]
    fir = matrix(diffs(X)) @ model['W'].ravel()
    lag = matrix(diffs(quad(v))) @ model['full_lag']
    return (raw, fir, lag, score)


def confirm(p, y):
    """Legacy zero-response diagnostic only. Use competition.decide for deployment."""
    z = p @ y / (np.sqrt(2) * SIG * max(np.linalg.norm(p), 1e-12))
    gain = 1 - np.sum((y - p) ** 2) / max(y @ y, 1e-12)
    return (float(z), float(gain), bool(z > 3.5 and gain > 0.2))
