"""Paired differences, centered levels and candidate response functions."""
import numpy as np
from ..guarded.channels import kernel_matrices
from ..guarded.situations import motor


def grams(v, bank, queries=()):
    """Fixed feasible reference measure for all kernel centering. Test coordinates are only rows."""
    names, base = kernel_matrices(v, bank, list(queries))
    # Drop duplicated position scales and unstructured delta kernels.
    keep = [i for i, n in enumerate(names) if n not in ('pos0', 'pos1', 'suffix1', 'suffix4') and (not n.startswith('pos1-rbf'))]
    names = [names[i] for i in keep]
    K = list(base[keep])
    nb = 2 * len(bank)
    words = np.vstack([a[:, :, -4:] for a in [bank, *queries]]).reshape(-1, 4)
    a, b, c, d = np.moveaxis((words[:, None, :] == words[None, :nb, :]).astype(float), -1, 0)

    def put(h, n):
        K.append(h)
        names.append(n)
    put(c + d, 'recent')
    put(c * d, 'table')
    put(c + d + 0.55 * c * d, 'localcross')
    put(c * d + a * b, 'blocks')
    put(c + d + 0.38 * a * b, 'prefix')
    put(c + d + 0.38 * a * b + 0.55 * c * d, 'blocks_regular')
    put(c + d + 0.38 * (a + b) + 0.55 * c * d, 'nonlinear')
    for r in (0.1, 0.35, 0.69, 0.9):
        u = d + r * c + r ** 2 * b + r ** 3 * a
        put(u, 'linear' + str(r))
        put(u + 0.35 * u ** 2, 'quadratic' + str(r))
        put(u + 0.3 * (d * c + r * c * b + r ** 2 * a * b), 'adjacent' + str(r))
    # Responses depending primarily on one exponentially discounted input.
    for r in (0.7, 0.88, 0.96, 0.99):
        h = []
        for w in [bank, *queries]:
            p = motor(v, w).reshape(2 * len(w), -1)
            z = 0.5 * (p[:, 1:] + p[:, :-1]) - 0.6
            h.append(np.stack([z, z * z, np.abs(np.diff(p, axis=1))], axis=-1).transpose(0, 2, 1) @ r ** np.arange(z.shape[1] - 1, -1, -1))
        h = np.vstack(h)
        h -= h[:nb].mean(0)
        h /= h[:nb].std(0).clip(1e-07)
        put(h[:, :1] @ h[:nb, :1].T, 'scalar' + str(r))
        z = np.column_stack([h, h ** 2, h[:, 0] * h[:, 1], h[:, 0] * h[:, 2]])
        put(z @ z[:nb].T, 'smoothpoly' + str(r))
    # Generic constrained memories. Variable leak, clipping, and a gate that
    # resets the velocity-like coordinate on reaching a bound. These features are fixed engineering priors.
    for law in ('hold', 'reset', 'integrate'):
        batch = []
        for w in [bank, *queries]:
            u = motor(v, w).reshape(2 * len(w), -1)
            if law == 'hold':
                band = np.array([0.04, 0.09, 0.18, 0.28, 0.4, 0.55])
                h = np.zeros((len(u), len(band)))
                for a0 in u.T:
                    h = np.clip(h, a0[:, None] - band, a0[:, None] + band)
                batch.append(h)
            else:
                r = np.repeat([0.6, 0.8, 0.92, 0.97, 0.995], 9)
                lim = np.tile(np.geomspace(0.25, 8.0, 9), 5)
                h = np.zeros((len(u), len(r)))
                p = h.copy()
                for a0 in u.T:
                    a0 = a0[:, None]
                    h = r * h + (1 - r) * a0
                    new = p + (h - a0)
                    if law == 'reset':
                        h = np.where(abs(new) > lim, a0, h)
                    p = np.clip(new, -lim, lim)
                batch.append(np.column_stack([p / lim, h]))
        f = np.vstack(batch)
        f -= f[:nb].mean(0)
        f /= f[:nb].std(0).clip(0.025)
        put(f @ f[:nb].T, law)
        if law != 'hold':
            for group in range(3):
                idx = np.tile(np.arange(9), 10) // 3 == group
                a0 = f[:, idx]
                put(a0 @ a0[:nb].T, law + str(group))
    K = np.stack(K)
    K -= K.mean(2, keepdims=True)
    K -= K[:, :nb].mean(1, keepdims=True)
    K /= K[:, :nb].diagonal(axis1=1, axis2=2).mean(1)[:, None, None].clip(1e-10)
    assert np.isfinite(K).all()
    return (names, K)


def additional(v, bank, qs=()):
    n = 2 * len(bank)
    K = []
    for r in (1.0, 0.93):
        F = []
        for b in [bank, *qs]:
            z = b.reshape(-1, b.shape[-1])
            h = (np.eye(4)[z] * r ** np.arange(z.shape[1] - 1, -1, -1)[None, :, None]).sum(1)
            F.append(h)
        H = np.vstack(F)
        H -= H[:n].mean(0)
        M = H @ H[:n].T
        M /= np.diag(M[:n]).mean()
        R = M + 1
        diag = (H ** 2).sum(1) / np.mean((H[:n] ** 2).sum(1))
        D = (diag[:, None] + diag[None, :n] - 2 * M).clip(0.0)
        K.extend([M, R ** 2, R ** 3, np.exp(-0.35 * D), np.exp(-1.5 * D)])
    # Broad phase and saturation responses to aggregate command statistics.
    F = []
    for b in [bank, *qs]:
        a = motor(v, b).reshape(2 * len(b), -1) - 0.6
        F.append(np.stack([np.sum(a * a, 1), np.abs(a).sum(1), np.abs(np.diff(a, axis=1)).sum(1)], axis=1))
    H = np.vstack(F)
    H -= H[:n].mean(0)
    H /= H[:n].std(0).clip(0.01)
    for h in H.T:
        d = h[:, None] - h[:n]
        K.extend([np.exp(-0.6 * d * d), np.exp(-0.1 * d * d)])
    K = np.stack(K)
    K -= K.mean(2, keepdims=True)
    K -= K[:, :n].mean(1, keepdims=True)
    K /= K[:, :n].diagonal(axis1=1, axis2=2).mean(1)[:, None, None].clip(1e-10)
    return K
