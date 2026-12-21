"""Small bounded expression trees for residuals of a recurrent transition."""
import numpy as np


def structure(expr):
    """Strip coefficients and offsets, retaining operator order and input support."""
    op = expr[0]
    if op == "aff":
        return [op, [i for i, w in enumerate(expr[1]) if abs(w) > 1e-10]]
    return [op, *[structure(e) for e in expr[1:]]]


def evaluate(exprs, X, U):
    """Evaluate each tree separately. Neither normalization nor state is refit."""
    if not len(exprs):
        return np.empty((len(X), 0))
    x = np.concatenate((X, U), axis=1)

    def value(e):
        op = e[0]
        if op == "aff":
            return x @ np.asarray(e[1]) + e[2]
        if op == "tanh":
            return np.tanh(value(e[1]))
        if op == "sq":
            return np.square(value(e[1]))
        if op == "prod":
            return value(e[1]) * value(e[2])
        raise ValueError(op)

    return np.stack([value(e) for e in exprs], axis=1)


def generate(X, U, R):
    """Grow up to four reusable scalar trees from the current training set."""
    raw = np.concatenate((X, U), axis=1).astype(float)
    n, d = raw.shape
    center = raw.mean(0)
    scale = np.maximum(raw.std(0), .12)
    z = (raw-center) / scale
    y = np.asarray(R, dtype=float)
    # Orthogonalize against the affine span already available in a transition.
    a, s, _ = np.linalg.svd(np.column_stack((np.ones(n), z)), full_matrices=False)
    base = a[:, s > s[0]*1e-8]
    y = y - base @ (base.T @ y)

    # Signed pairwise contrasts and directions of high residual curvature.
    # The three tensors below respectively use states, controls and their union.
    eye = np.eye(d)
    i, j = np.triu_indices(d, 1)
    same = (i < X.shape[1]) == (j < X.shape[1])
    i, j = i[same], j[same]
    dirs = [eye, eye[i]+eye[j], eye[i]-eye[j]]
    r = np.linalg.svd(y, full_matrices=False)[0][:, :2]
    for idx in (eye[:X.shape[1]], eye[X.shape[1]:], eye):
        q = z @ idx.T
        moment = (q.T[None, :, :]*r.T[:, None, :]) @ q
        _, v = np.linalg.eigh(moment)
        v = v[:, :, [0, -1]].transpose(0, 2, 1).reshape(-1, len(idx)) @ idx
        v *= np.where(v[np.arange(len(v)), np.argmax(abs(v), axis=1)] < 0., -1., 1.)[:, None]
        dirs.append(v)
    dirs = np.concatenate(dirs)
    proj = z @ dirs.T
    norm = np.maximum(proj.std(0), .35)
    proj /= norm
    coeff = dirs / (norm[:, None] * scale)

    def gate(j, gain, shift=0.):
        w = gain * coeff[j]
        return ["tanh", ["aff", w.tolist(), float(-center @ w - gain*shift)]]

    # Vectorized search. The syntax is materialized only for admitted terms.
    groups = []
    def group(values, syntax, price):
        groups.append((values, syntax, price))

    soft = np.tanh(.55*proj)
    group(soft, lambda j: gate(j, .55), 1.)
    group(soft**2, lambda j: ["sq", gate(j, .55)], 1.)
    group(np.tanh(1.6*proj), lambda j: gate(j, 1.6), 1.02)
    thresholds = np.quantile(proj, [.23, .50, .77], axis=0)
    for shift in thresholds:
        split = np.tanh(4.0*(proj-shift))
        group(split, lambda j, t=shift: gate(j, 4., t[j]), 1.12)
        for k in range(X.shape[1], d):
            group(split * soft[:, k:k+1],
                  lambda j, t=shift, k=k: ["prod", gate(j, 4., t[j]), gate(k, .55)], 1.14)
    for k in range(d):
        group(soft * soft[:, k:k+1],
              lambda j, k=k: ["prod", gate(j, .55), gate(k, .55)], 1.04)

    terms = []
    for stage in range(4):
        values = np.concatenate([v for v, _, _ in groups], axis=1)
        prices = np.repeat([p for v, f, p in groups], len(dirs))
        b = values - base @ (base.T @ values)
        energy = np.sum(b*b, axis=0)
        reduction = np.sum((y.T @ b)**2, axis=0) / ((energy+.08)*prices)
        pos = int(reduction.argmax())
        if not (reduction[pos] > 1e-13 and energy[pos] > 1e-10):
            break
        row, column = divmod(pos, len(dirs))
        chosen = groups[row][1](column)
        terms.append(chosen)
        q = b[:, pos] / np.sqrt(energy[pos])
        y -= q[:, None] * (q @ y)
        base = np.column_stack((base, q))
        if stage < 3:
            # Child candidates only exist if their parent explained a residual.
            group(values[:, pos:pos+1] * soft,
                  lambda j, parent=chosen: ["prod", parent, gate(j, .55)], 1.10+.03*stage)
    if not terms:
        # No residual signal. Supply one low-complexity proposal for validation.
        terms.append(gate(0, .55))
    return terms
