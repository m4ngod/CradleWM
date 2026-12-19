"""Fixed structured-kernel regression for endpoint contrasts. NumPy only."""
import numpy as np

NOISE2 = 2 * .35**2


def _channels(x):
    # A fixed direction bank with axis, planar and diagonal directions.
    axes = np.eye(3)
    pair = np.array([axes[i] + s * axes[j] for i in range(3)
                     for j in range(i) for s in (-1, 1)])
    v = np.vstack([axes, pair, [[1., i, j] for i in (-1, 1) for j in (-1, 1)]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (x @ v.T).transpose(2, 0, 1)


def _basis(z, bandwidth):
    # Gaussian bumps with overlapping coverage and a separate tilt.
    grid = np.linspace(-1.25, 1.25, 9 if bandwidth > .3 else 15)
    a = np.exp(-.5 * ((z[..., None] - grid) / bandwidth)**2)
    return np.concatenate([a, .4 * z[..., None], .5 * np.ones_like(z[..., None])], -1)


def _blocks(x, needed=None):
    """Yield named stacks [kernel index, example, coordinate]."""
    def include(name):
        return needed is None or name in needed

    z = _channels(x)
    u = z[:3]
    d = np.diff(u, axis=-1)
    first = u[..., 0]
    last = u[..., -1]
    mu = u.mean(-1)
    span = last - first
    # Fixed temporal windows. The same basis is shared across time.
    for kind, a in (('level', z), ('step', d / np.sqrt(2)),
                    ('history', np.cumsum(u, axis=-1) / np.sqrt(np.arange(1, 9)))):
        for bandwidth in (.41, .185):
            label = kind + str(bandwidth)
            name = label + '_pooled'
            prod = label + '_products'
            local = label + '_local'
            if not any(map(include, (name, prod, local))):
                continue
            b = _basis(a, bandwidth)
            m = b.mean(2)
            edge = b[:, :, -1]
            delta = edge - b[:, :, 0]
            if include(name):
                decay = .67**np.arange(a.shape[-1]-1, -1, -1)
                tail = (b * decay[None, None, :, None]).sum(2) / decay.sum()
                yield name, np.concatenate([m, edge, delta, tail], 0)
            if kind == 'history':
                continue
            # Tensor products between nonlinear summaries and another channel.
            if include(prod):
                ls = []
                gates = (mu, last, span) if kind == 'level' else (mu, last)
                for vec, factors in [(m[:3], gates), (edge[:3], (mu,)), (delta[:3], (mu,))]:
                    for gate in factors:
                        ls.append((vec[:, None] * gate[None, :, :, None]).reshape(9, len(x), -1))
                yield prod, np.concatenate(ls)
            if include(local):
                # Convolutional interaction kernels on aligned or lagged readings.
                ls = []
                for gate in (u[:, :, 1:], u[:, :, :-1], d, d*d):
                    f = np.einsum('intp,jnt->ijnp', b[:3, :, -7:], gate) / 7.
                    ls.append(f.reshape(9, len(x), -1))
                if kind == 'level':
                    f = np.einsum('intp,jnt->ijnp', b[:3], u) / 8.
                    ls.append(f.reshape(9, len(x), -1))
                yield local, np.concatenate(ls)
    if include('path') or include('joint'):
        vel = np.diff(z, axis=2)
        paths = np.cumsum(z, axis=2)
        def stats(v):
            return np.stack([v[..., 0], v[..., -1], v.mean(-1), v.std(-1),
                             v.max(-1), v.min(-1), np.abs(v).mean(-1)], axis=-1)
        a, b, h = stats(z), stats(vel), stats(paths)
        if include('path'):
            yield 'path', np.concatenate([a, b, h], 0)
        if include('joint'):
            yield 'joint', np.concatenate([a, b * .65, h * .5], -1)
    if include('pooled'):
        yield 'pooled', np.stack([a.transpose(1, 0, 2).reshape(len(x), -1)
                                  for a in (u, np.tanh(2*u), u*u, np.abs(u))])
    if include('coupling'):
        # Second moments across channels, pooled before linear or nonlinear readout.
        blocks = []
        for lag in range(4):
            seq = x[:, lag:, :, None] * x[:, :8-lag, None, :]
            blocks.append(seq.mean(1).reshape(len(x), 9))
        for a in (last, first, span, mu, u.std(-1), np.abs(d).mean(-1)):
            for beta in (last, mu):
                blocks.append((a.T[:, :, None] * beta.T[:, None, :]).reshape(len(x), 9))
        yield 'coupling', np.stack(blocks)
    if include('quadratic'):
        # Smooth pair kernels on local coordinates, including velocities of
        # latent coordinates. Pool cross-products before fitting the GP.
        f = _basis(u, .41)[..., ::2]
        i, j = np.triu_indices(f.shape[-1])
        out = []
        for a in (f[:, :, 1:], np.diff(f, axis=2)):
            b = a[..., i]*a[..., j]
            out.append(b.mean(2))
            for gate in (u[:, :, 1:], d):
                pair = np.einsum('intp,jnt->ijnp', b, gate) / 7.
                out.append(pair.reshape(9, len(x), -1))
        yield 'quadratic', np.concatenate(out)
    if include('memory'):
        # A bank of causal filters with bounded and unbounded scalar readouts.
        out = []
        dt = np.arange(8)[:, None] - np.arange(8)
        for decay in (.35, .75, .95):
            filt = np.tril(decay**dt)
            filt /= np.linalg.norm(filt, axis=1, keepdims=True)
            state = u @ filt.T
            b = _basis(state, .32)
            out += [b.mean(2), b[:, :, -1]]
            pair = np.einsum('intp,jnt->ijnp', b, u) / 8.
            out.append(pair.reshape(9, len(x), -1))
        yield 'memory', np.concatenate(out)
    if include('mix'):
        # Scalar smooth readouts of projected summaries.
        funcs = np.concatenate([z.mean(-1)*2.4, z.max(-1), z.min(-1),
                                (z[..., -1] - z[..., 0])*.7,
                                np.diff(z, axis=-1).std(-1)], axis=0)
        yield 'mix', _basis(funcs, .34)


def _design(F):
    # Add a random intercept and normalize signal variance on training rows.
    norm = np.sqrt(np.mean(np.sum(F*F, axis=-1), axis=1)).clip(1.e-7)
    B = F / norm[:, None, None]
    return np.concatenate([B, np.full((*B.shape[:2], 1), .55)], axis=2), norm


def _score(B, y, relative):
    # Feature-space solve. Use the determinant lemma and a nonnegative residual
    # expression to avoid cancellation when one group fits nearly exactly.
    _, n, p = B.shape
    T = B.transpose(0, 2, 1)
    G = T @ B + relative * np.eye(p)
    w = np.linalg.solve(G, (T @ y)[..., None])[..., 0]
    resid = y - (B @ w[..., None])[..., 0]
    quad = (resid*resid).sum(1) / relative + (w*w).sum(1)
    logdet = np.linalg.slogdet(G)[1] + (n-p) * np.log(relative)
    score = logdet + (n+2) * np.log(NOISE2 + quad)
    return score, w


def fit(x, y):
    """Fit only on supplied support data and return a stateless batch predictor."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or x.shape != (len(y), 8, 3) or len(y) < 4:
        raise ValueError('Expected x[n,8,3] and y[n], n >= 4')
    reg = float(np.clip(NOISE2 / np.maximum(y @ y / len(y), 1.e-10), .006, .6))
    options = []
    for name, F in _blocks(x):
        B, norm = _design(F)
        score, w = _score(B, y, reg)
        alt, v = _score(B, y, max(.16, reg * 2.))
        use = alt < score
        w[use] = v[use]
        score = np.minimum(score, alt)
        for i in np.argsort(score)[:16]:
            options.append((score[i], name, i, w[i, :-1].copy()/norm[i], .55*w[i, -1]))
    top = sorted(options, key=lambda a: a[0])[:16]
    prob = np.exp((top[0][0] - np.array([a[0] for a in top])) / 4.)
    prob /= prob.sum()
    members = {}
    bias = 0.
    for mass, (_, name, i, w, b) in zip(prob, top):
        if mass < 1.e-11:
            continue
        members.setdefault(name, []).append((i, mass*w))
        bias += mass*b

    def predict(A):
        A = np.asarray(A, dtype=float)
        if A.ndim != 3 or A.shape[1:] != (8, 3):
            raise ValueError('Expected A[m,8,3]')
        if len(A) == 0:
            return np.empty(0)
        out = np.full(len(A), bias)
        for name, block in _blocks(A, members):
            for i, w in members[name]:
                out += block[i] @ w
        return out
    return predict
