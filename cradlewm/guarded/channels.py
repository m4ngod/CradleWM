"""Observation model for repeated, resettable, scalar response experiments.
No simulator, object label or query values are inputs to this file.
"""
import numpy as np
from .situations import motor
from .induce import choose
SD = 0.35
# Variances for a pair-common offset and RMS scales on orthonormal differences.
DRIFT = np.array([0.0, 0.35, 1.0, 3.0, 10.0, 30.0, 100.0])
AMP = np.r_[0.0, 0.12 * 2.0 ** np.arange(10)]


def design(bank):
    indices, _ = choose(bank, lambda ids: np.zeros(len(ids)), 'spread', 1)
    return np.asarray(indices)


def bases(v, word):
    raw = motor(v, word)
    x = raw.reshape(-1, raw.shape[-1])
    a = np.diff(x, axis=1)
    s = 0.5 * (x[:, 1:] + x[:, :-1]) - 0.6
    cols = np.stack([s, a, 0.5 * abs(a), s * s], axis=-1)
    vec = {}
    # A bank of exponentially discounted time traces, unknown timescale.
    for j, rho in enumerate((0.36, 0.63, 0.79, 0.88, 0.925, 0.95, 0.97, 0.985, 0.993)):
        coeff = rho ** np.arange(s.shape[-1] - 1, -1, -1)
        z = np.einsum('ntk,t->nk', cols, coeff)
        vec['trace%d' % j] = z
    # Damped responses and bounded nonlinear responses to the same command.
    modes = (0.91, 0.97, 0.994)
    freq = np.array([0.12, 0.22, 0.36, 0.55, 0.87, 1.27, 1.97])
    for j, rho in enumerate(modes):
        w = (rho * np.exp(1j * freq[:, None])) ** np.arange(s.shape[-1] - 1, -1, -1)
        y = s @ w.T
        vec['osc%d' % j] = np.column_stack([y.real, y.imag])
    rate = 1.0 / np.array([2.0, 5.0, 13.0, 32.0, 90.0])
    z = np.zeros((len(s), len(rate)))
    for u in s.T:
        z += (u[:, None] - z) * rate
    vec['smooth'] = z
    # Generic state-dependent forgetting. Gates depend on signed and unsigned excursions.
    thresholds = np.repeat([-0.25, 0.0, 0.25], 6)
    signs = np.tile([1.0, -1.0], 9)
    coef = np.tile(np.repeat([0.4, 1.6, 6.0], 2), 3)
    h = np.zeros((len(s), len(coef)))
    for u in s.T:
        forget = np.exp(-0.018 - coef * np.maximum(0.0, (u[:, None] - thresholds) * signs))
        h = h * forget + u[:, None]
    vec['gate'] = h
    # Linear and nonlinear functions of multiple recent commands.
    f = np.eye(4)[word.reshape(len(s), -1)[:, ::-1]]
    for j, rho in enumerate((0.28, 0.65, 1.0)):
        z = f[:, :4] * rho ** np.arange(4)[None, :, None]
        vec['pos%d' % j] = z.reshape(len(z), -1)
    for j in [1, 2, 3, 4]:
        chunks = [np.eye(4 ** j)[(f[:, i:i + j].argmax(-1) * 4 ** np.arange(j)).sum(1)] * 0.58 ** i for i in range(5 - j)]
        vec['suffix%d' % j] = np.concatenate(chunks, axis=1)
    return vec


def kernel_matrices(v, x, queries):
    # All norms and centering constants come solely from supported, unlabeled commands.
    train = bases(v, x)
    target = [bases(v, q) for q in queries]
    names = []
    mats = []
    for name, d in train.items():
        h = np.vstack([d] + [f[name] for f in target]) - d.mean(0)
        h /= np.sqrt(np.maximum(1e-10, (h[:len(d)] ** 2).mean(0, keepdims=True)))
        K = h @ h[:len(d)].T / h.shape[1]
        names.append(name)
        mats.append(K)
        if name in ('smooth', 'gate', 'osc1', 'pos1', 'pos2'):
            dist = np.maximum(0.0, (h * h).mean(1)[:, None] + (h[:len(d)] ** 2).mean(1) - 2 * K)
            for r in (0.25, 1.0, 4.0):
                names.append(name + '-rbf' + str(r))
                mats.append(np.exp(-r * dist))
    return (names, np.stack(mats))


def contrasts(n, paired_only=False):
    I = np.eye(n)
    delta = np.kron(I, [[1.0, -1.0]]) / np.sqrt(2.0)
    if paired_only:
        return delta
    # Helmert rows remove the unknown constant offset, leaving n-1 matched means.
    H = np.zeros((n - 1, n))
    for j in range(1, n):
        H[j - 1, :j] = 1
        H[j - 1, j] = -j
        H[j - 1] /= np.sqrt(j * (j + 1.0))
    return np.vstack([delta, np.kron(H, [[1.0, 1.0]]) / np.sqrt(2.0)])


class Bank:

    def __init__(self, v, x, queries):
        self.n = n = len(x)
        self.names, G = kernel_matrices(v, x, queries)
        self.parts = []
        q = G[:, 2 * n::2] - G[:, 2 * n + 1::2]
        for only in [True, False]:
            T = contrasts(n, only)
            K = T @ G[:, :2 * n] @ T.T
            scale = np.diagonal(K, axis1=1, axis2=2)[:, :n].mean(1)
            K = K / np.maximum(1e-09, scale[:, None, None])
            L = q @ T.T / np.maximum(1e-09, scale[:, None, None])
            for tau in [0.0] if only else DRIFT:
                # Whiten sensor noise. Common bias vanishes on the first n rows.
                sd = np.full(len(T), SD)
                sd[n:] = np.hypot(SD, np.sqrt(2.0) * tau)
                e, U = np.linalg.eigh(K / sd[None, :, None] / sd[None, None, :])
                Z = 1.0 + np.maximum(e[:, None, :], 0.0) * AMP[None, :, None] ** 2
                self.parts.append((T / sd[:, None], U, L / sd[None, None, :] @ U, 1.0 / Z, -np.log(sd).sum() - 0.5 * np.log(Z).sum(-1)))

    def solve(self, readings):
        # For each kernel and drift use exact Gaussian marginal likelihood over scale.
        y = np.asarray(readings, float)
        if y.shape != (self.n, 2) or not np.isfinite(y).all():
            raise ValueError('readings')
        outputs = []
        ll = []
        for T, U, V, inv, ld in self.parts:
            rel = T @ y.reshape(-1)
            h = U.transpose(0, 2, 1) @ rel
            ln = ld - 0.5 * (inv * h[:, None, :] ** 2).sum(2)
            norm = np.logaddexp.reduce(ln, axis=1)
            prob = np.exp(ln - norm[:, None])
            coef = (prob[..., None] * AMP[None, :, None] ** 2 * inv).sum(1)
            outputs.append((V @ (h * coef)[..., None])[..., 0])
            ll.append(norm)
        p = np.stack(outputs)
        w = np.stack(ll)
        basic = np.array([name in ('pos0', 'pos1', 'pos2') for name in self.names])

        def mean(idx, mask=slice(None)):
            scores = w[idx, mask]
            a = np.exp(scores - scores.max())
            a /= a.sum()
            return (np.tensordot(a, p[idx, mask], axes=([0, 1], [0, 1])), a)
        d, _ = mean(slice(0, 1))
        stable, _ = mean(slice(1, 2))
        adaptive, a = mean(slice(1, None))
        simple, _ = mean(slice(1, None), basic)
        return (dict(delta=d, stable=stable, joint=adaptive, simple=simple), dict(drift=float(a.sum(1) @ DRIFT), p_clean=float(a[0].sum()), kernel=self.names[int(a.sum(0).argmax())]))
