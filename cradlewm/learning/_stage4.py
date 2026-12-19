"""Stage 4 readers with hard channel selection and soft drift averaging."""
import numpy as np
from ..guarded.channels import AMP, DRIFT, SD, contrasts, kernel_matrices


def candidates(v, x, queries):
    names, G = kernel_matrices(v, x, queries)
    pool = []
    spec = []
    n = len(x) * 2

    def add(name, K, m, e):
        pool.append(K)
        spec.append((name, m, e))
    for name, k in zip(names, G):
        if name.startswith('pos') or name == 'suffix1':
            continue
        # Recurrent nonlinear time filters are kept as soft competitors.
        if name.startswith('suffix'):
            add(name, k, int(name[-1]) > 2, 1)
        else:
            add(name, k, 1, int(name.startswith('gate') or 'rbf' in name))
    lags = np.vstack([u[:, :, -4:] for u in [x] + queries]).reshape(-1, 4)
    D = (lags[:, None, :] == lags[None, :n, :]).astype(float)
    local = D[:, :, -2:].sum(2)
    remote = D[:, :, :2].sum(2)
    interaction = D[:, :, -2] * D[:, :, -1]
    add('local', local, 0, 0)
    for j, r in enumerate((0.08, 0.45, 1.0)):
        add('history' + str(j), local + r * remote, 1, 0)
        add('local_curve' + str(j), local + 2 * r * interaction, 0, 1)
        add('mixed' + str(j), local + r * remote + interaction, 1, 1)
    return (np.stack(pool), spec)


def posterior(K, y, pair_only):
    # Same prior on the RMS contrast scale for every representation.
    n = len(y)
    T = contrasts(n, pair_only)
    g = T @ K[:, :2 * n] @ T.T
    scale = np.maximum(1e-09, np.diagonal(g, axis1=1, axis2=2)[:, :n].mean(1))[:, None, None]
    g /= scale
    eigen, U = np.linalg.eigh(g)
    Z = SD ** 2 + np.maximum(0.0, eigen[:, None, :]) * AMP[None, :, None] ** 2
    proj = U.transpose(0, 2, 1) @ (T @ y.ravel())
    ll = -0.5 * (np.log(Z) + proj[:, None, :] ** 2 / Z).sum(-1)
    logp = np.logaddexp.reduce(ll, axis=1)
    coeff = (np.exp(ll - logp[:, None])[:, :, None] * AMP[None, :, None] ** 2 / Z).sum(1)
    alpha = (U @ (proj * coeff)[..., None])[..., 0] @ T / scale[:, 0]
    return (logp, alpha)


def weight_scores(ll):
    a = np.exp(ll - np.max(ll))
    return a / a.sum()


def hard(v, x, y, meta, queries):
    K, spec = candidates(v, x, queries)
    flags = np.array(meta['flags'], int)
    # Log prior tilts by one factor of nine per matched diagnostic.
    matching = np.array([t[1:] for t in spec], int) == flags[:2]
    strength = np.full(2, np.log(9.0))
    if meta['target'] < 2 and meta['supported'] is not None:
        strength[meta['target']] += np.log(3.0) * (1 if meta['supported'] else -1)
    tilt = matching @ strength
    use_delta = bool(flags[2])
    ll, alpha = posterior(K, y, use_delta)
    G = K[:, len(x) * 2::2] - K[:, len(x) * 2 + 1::2]
    f = np.einsum('kqt,kt->kq', G, alpha)
    probs = weight_scores(ll + tilt)
    votes = dict(favorite=spec[int(probs.argmax())][0], weight=float(probs.max()), delta=use_delta)
    return (probs @ f, votes)


def responses(v, x, qs):
    names, base = kernel_matrices(v, x, qs)
    tag = [(1, 'rbf' in name or name.startswith('gate') or 'suffix' in name) for name in names]
    fields = np.vstack([a[:, :, -4:] for a in [x] + qs]).reshape(-1, 4)
    n = len(x) * 2
    eq = (fields[:, None, :] == fields[None, :n, :]).astype(float)
    a, b, c, d = np.moveaxis(eq, -1, 0)
    ext = []

    def put(u, name, M, E):
        names.append(name)
        tag.append((M, E))
        ext.append(u)
    put(c + d, 'recent', 0, 0)
    # A longer memory and a recent interaction are separable choices.
    for w in (0.16, 1.0):
        put(c + d + w * (a + b), 'older' + str(w), 1, 0)
        put(c + d + w * c * d, 'curve' + str(w), 0, 1)
        put(c + d + w * (a + b) + c * d, 'combined' + str(w), 1, 1)
        put(c + d + w * a * b, 'prefix' + str(w), 1, 0)
        put(c + d + w * a * b + c * d, 'blocks' + str(w), 1, 1)
    put(c * d, 'saturated_suffix', 0, 1)
    put(c * d + a * b, 'saturated_blocks', 1, 1)
    # Time-filtered dyadic interactions with decay across more distant inputs.
    for w in (0.3, 0.75):
        u = d + w * c + w ** 2 * b + w ** 3 * a
        put((1.0 + u) ** 2, 'quadratic' + str(w), 1, 1)
    return (names, np.array(tag, int), np.concatenate([base, np.stack(ext)]), len(base))


def soft(v, x, y, m, qs):
    names, tags, G, old = responses(v, x, qs)
    n = len(x)
    T = contrasts(n)
    g = T @ G[:, :2 * n] @ T.T
    z = np.maximum(np.diagonal(g, axis1=1, axis2=2)[:, :n].mean(1), 1e-09)[:, None, None]
    L = (G[:, 2 * n::2] - G[:, 2 * n + 1::2]) @ T.T / z
    evidence = []
    output = []
    for tau in DRIFT:
        sd = np.full(len(T), SD)
        sd[n:] = np.hypot(SD, np.sqrt(2.0) * tau)
        e, U = np.linalg.eigh(g / z / sd[None, :, None] / sd[None, None, :])
        Z = 1.0 + np.maximum(e[:, None, :], 0.0) * AMP[None, :, None] ** 2
        h = U.transpose(0, 2, 1) @ (T @ y.ravel() / sd)
        ll = -np.log(sd).sum() - 0.5 * (np.log(Z) + h[:, None, :] ** 2 / Z).sum(-1)
        norm = np.logaddexp.reduce(ll, axis=1)
        coef = (np.exp(ll - norm[:, None]) * AMP[None, :] ** 2)[:, :, None] / Z
        alpha = (U @ (h * coef.sum(1))[..., None])[..., 0] / sd
        evidence.append(norm)
        output.append(np.einsum('kqt,kt->kq', L, alpha))
    ell = np.stack(evidence)
    f = np.stack(output)
    flag = np.array(m['flags'], int)
    strength = np.full(3, np.log(3.0))
    if m['target'] < 3 and m['supported'] is not None:
        strength[m['target']] += np.log(2.0) * (1 if m['supported'] else -1)
    me = (tags == flag[:2]) @ strength[:2]
    o = ((DRIFT >= 1.0) == flag[2])[:, None] * strength[2]
    a = weight_scores(ell + o + me)
    return (np.sum(a[:, :, None] * f, axis=(0, 1)), dict(drift=float(a.sum(1) @ DRIFT), favorite=names[int(np.argmax(a.sum(0)))], extra_mass=float(a[:, old:].sum())))
