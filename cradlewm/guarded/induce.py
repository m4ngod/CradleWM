"""Deterministic local system growth from paired interventions. No simulator input."""
import numpy as np
SIG = 0.35 * np.sqrt(2)
K = 4
# h'=M[action]@[h,1]; read out coordinate zero. M is learned independently per object.


def forward(words, bundle, jac=False):
    x = words.reshape(-1, words.shape[-1])
    b, k, r, s = bundle.shape
    assert k == K and s == r + 1
    h = np.zeros((b, len(x), r))
    hist = []
    for letter in x.T:
        aug = np.concatenate([h, np.ones((*h.shape[:-1], 1))], -1)
        m = bundle[:, letter]
        if jac:
            hist.append((aug, m, letter))
        h = (m @ aug[..., None])[..., 0]
    y = h[:, ::2, 0] - h[:, 1::2, 0]
    if not jac:
        return y
    delta = np.zeros_like(h)
    delta[:, :, 0] = 1.0
    J = np.zeros((b, len(words), k, r, s))
    for aug, m, letter in reversed(hist):
        prod = delta[..., None] * aug[:, :, None, :]
        for side, sign in ((0, 1.0), (1, -1.0)):
            J[:, np.arange(len(words)), letter[side::2]] += sign * prod[:, side::2]
        delta = (delta[..., None, :] @ m[:, :, :, :r])[..., 0, :]
    return (y, J.reshape(b, len(words), -1))


def penalty(r, noise):
    # Temperature is set by label scale. Shrink action-specific operators toward a shared mean.
    size = K * r * (r + 1)
    Q = np.zeros((size, size))
    cols = np.arange(size).reshape(K, r, r + 1)
    for i in range(r):
        for j in range(r + 1):
            idx = cols[:, i, j]
            if j == r:
                block = np.eye(K) * 0.55 + np.ones((K, K)) * 0.25
            else:
                block = np.eye(K) + 5.0 * (np.eye(K) - np.ones((K, K)) / K)
            Q[np.ix_(idx, idx)] = block
    return Q[None] * np.clip(1.2 * noise ** 2 + 0.006, 0.006, 0.5)[:, None, None]


def solve_rank(x, y, masks, parent, r):
    # Every fold is isolated, including scale and the lower-order warm start.
    b = len(masks)
    scale = np.sqrt(np.sum(masks * y ** 2, 1) / masks.sum(1) + SIG ** 2)
    target = y[None] / scale[:, None]
    R = penalty(r, SIG / scale)
    seed = np.zeros((b, K, r, r + 1))
    if r == 1:
        Z = np.eye(K)[x[:, :, -1]]
        Z = Z[:, 0] - Z[:, 1]
        U = Z.T[None] * masks[:, None]
        seed[:, :, 0, -1] = np.linalg.solve(U @ Z + 0.25 * np.eye(K), U @ target[:, :, None])[..., 0]
        seed[:, :, 0, 0] = 0.25
    else:
        seed[:, :, :-1, :-2] = parent[:, :, :, :-1]
        seed[:, :, :-1, -1] = parent[:, :, :, -1]
        # A zero appended channel gives zero first derivatives. Break that degeneracy by
        # projecting the unexplained terminal response onto earlier input contrasts.
        err = target - forward(x, parent)
        z = np.eye(K)[x[:, :, -min(r, x.shape[-1])]]
        z = z[:, 0] - z[:, 1]
        u = z.T[None] * masks[:, None, :]
        beta = np.linalg.solve(u @ z + 0.1 * np.eye(K), u @ err[:, :, None])[..., 0]
        seed[:, :, 0, -2] = 0.37
        seed[:, :, -1, -1] = np.clip(beta * 1.5, -1.0, 1.0)
        seed[:, :, -1, 0] = -0.08
    variants = [seed, seed.copy()]
    if r == 1:
        variants[1][:, :, 0, 0] = -0.35
    else:
        variants[1][:, :, -1, 0] = 0.22
        variants[1][:, :, -1, -2] = 0.58
        variants[1][:, :, -1, -1] += 0.1 * np.array([1.0, -1.0, 1.0, -1.0])
    M = np.concatenate(variants)
    Q = np.tile(R, (2, 1, 1))
    mask = np.tile(masks, (2, 1))
    t = np.tile(target, (2, 1))
    damp = np.full(len(M), 0.14)

    def value(obj, f):
        z = obj.reshape(len(obj), -1)
        return (mask * (t - f) ** 2).sum(1) + np.einsum('bi,bij,bj->b', z, Q, z)
    for step in range(17):
        f, J = forward(x, M, True)
        v = value(M, f)
        U = J.transpose(0, 2, 1) * mask[:, None, :]
        a = U @ J + Q
        g = U @ (t - f)[..., None] - Q @ M.reshape(len(M), -1, 1)
        shift = np.linalg.solve(a + damp[:, None, None] * np.eye(a.shape[-1]), g)
        proposal = M + shift.reshape(M.shape)
        # Bound extrapolation from unstable fits without imposing a law from the plant.
        eig = np.linalg.eigvals(proposal[..., :r])
        radius = np.max(abs(eig), axis=-1)
        proposal[..., :r] /= np.maximum(1.0, radius / 0.995)[..., None, None]
        q = value(proposal, forward(x, proposal))
        better = q < v
        M[better] = proposal[better]
        damp = np.clip(damp * np.where(better, 0.47, 4.0), 1e-05, 100000.0)
    costs = value(M, forward(x, M)).reshape(2, b)
    idx = costs.argmin(0) * b + np.arange(b)
    return (M[idx], scale)


def evidence(y):
    # Three prefix differences times four common continuations, independent Gaussian errors.
    mat = y[:12].reshape(3, 4)
    singular = np.linalg.svd(mat, compute_uv=False)
    return (singular, float(np.sum((mat - mat.mean(1, keepdims=True)) ** 2) / SIG ** 2))


def grow(x, y, grid=True):
    if len(x) != len(y) or len(x) < 12 or (not np.isfinite(y).all()):
        raise ValueError('bad support')
    masks = np.vstack([np.ones(len(x)), np.arange(len(x))[None, :] % 4 != np.arange(4)[:, None]]).astype(float)
    if grid:
        # Rotate the holdout across rows instead of leaving one whole action unobserved.
        masks[1:, :12] = (np.arange(12) + np.arange(12) // 4) % 4 != np.arange(4)[:, None]
        sv, variation = evidence(y)
        lower = int((sv > 5.6 * SIG).sum())
    else:
        sv = np.zeros(3)
        lower = 0
        variation = 0
    all_models = []
    cv = []
    loss = []
    parent = None
    for r in range(1, 4):
        parent, scale = solve_rank(x, y, masks, parent, r)
        fitted = forward(x, parent) * scale[:, None]
        out = np.sum(fitted[1:] * (1.0 - masks[1:]), axis=0)
        cv.append(float(np.mean((out - y) ** 2)))
        loss.append(float(np.mean((fitted[0] - y) ** 2)))
        all_models.append((parent[:1], float(scale[0])))
    # Ranks above the selected rank are kept as shadow comparators, not compared on the challenge.
    rank = 0
    reasons = []
    for nxt in (1, 2):
        certificate = lower > nxt
        residual = cv[rank] > 1.65 * SIG ** 2
        if certificate or (residual and cv[nxt] + 0.015 < 0.91 * cv[rank]):
            rank = nxt
            reasons.append('rank' if certificate else 'heldout')
    return (all_models, dict(rank=rank + 1, lower=lower, singular=sv.tolist(), fixed_test=variation, reasons=reasons, cv=cv, loss=loss))


def predict(model, z):
    return forward(z, model[0])[0] * model[1]


def choose(bank, read, policy, seed):
    # Three rounds of four pairs after the panel. Static uses the same feature-space diversity.
    E = np.eye(K)[bank]
    phi = E[:, :, ::-1, :].reshape(len(bank), 2, -1)
    # Position-sensitive design with coverage of ordered adjacent pairs.
    joint = (E[:, :, 1:, :, None] * E[:, :, :-1, None, :]).reshape(len(bank), 2, -1)
    phi = np.concatenate([phi, 0.4 * joint], -1)
    Z = phi[:, 0] - phi[:, 1]
    rnd = np.random.default_rng(seed)
    if policy in ('spread', 'random'):
        ids = []
    else:
        ids = list(range(12))
    seen = list(read(ids)) if ids else []
    while len(ids) < 24:
        extra = np.zeros(len(bank))
        if policy == 'active':
            mask = np.ones((1, len(ids)))
            p = None
            forecasts = []
            for r in (1, 2):
                p, scale = solve_rank(bank[ids], np.array(seen), mask, p, r)
                forecasts.append(forward(bank, p)[0] * scale[0])
            d = abs(forecasts[0] - forecasts[1])
            extra = 0.8 * d / max(d.max(), 2.0 * SIG)
        new = []
        for _ in range(4):
            rows = Z[ids + new]
            if policy == 'random':
                score = rnd.random(len(bank))
            else:
                g = Z @ rows.T
                var = (Z ** 2).sum(1) - np.sum(g @ np.linalg.inv(rows @ rows.T + 0.08 * np.eye(len(rows))) * g, 1)
                score = var / (0.0001 + var.max()) + extra
            score[ids + new] = -np.inf
            new.append(int(score.argmax()))
        ids.extend(new)
        seen.extend(read(new))
    return (ids, np.array(seen))
