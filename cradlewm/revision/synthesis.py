"""Grow a stable scalar recurrence from one-sided, locally observed features.
No simulator, query labels, object labels or hidden constants are inputs.
"""
import numpy as np


def inputs(paths):
    s = 0.5 * (paths[..., 1:] + paths[..., :-1])
    a = np.diff(paths, axis=-1)
    return np.stack((s, a, abs(a)), 0)
# Atom = (channel, direction, knot, nonnegative weight); channel -1 is bias.


def table(programs):
    a = np.zeros((len(programs), max((len(p) for p in programs)), 4))
    for i, p in enumerate(programs):
        a[i, :len(p)] = p
    return a


def response(features, programs):
    s, a, ab = features
    terms = table(programs)
    z = np.ones((len(programs),) + s.shape)
    for part in terms.transpose(1, 0, 2):
        k, d, t, b = part.T
        f = features[np.maximum(0, k.astype(int))]
        z += np.maximum(0, f * d[:, None, None, None] - t[:, None, None, None]) * b[:, None, None, None]
    weights = np.cumprod(1.0 / z[..., ::-1], axis=-1)[..., ::-1]
    # All responses are based on one scalar h. The linear input drive is fit jointly.
    return np.stack([(w[:, :, 0] - w[:, :, 1]).sum(-1) for w in (weights, weights * (s - 0.6), weights * a, weights * ab)], -1)


def fit_all(feat, prog, y):
    X = response(feat, prog)
    # Two nested drives. Evaluate each by leaving out complete pairs.
    all_cost = []
    coefs = []
    for j in (2, 4):
        v = X[:, :, :j]
        vt = v.swapaxes(1, 2)
        lhs = vt @ v + np.diag([0.0004, 0.002, 0.018, 0.018][:j])
        inv = np.linalg.inv(lhs) @ vt
        b = inv @ y
        loo = (y - (v @ b[..., None])[..., 0]) / np.maximum(1e-09, 1.0 - (v * inv.swapaxes(1, 2)).sum(-1))
        loss = (loo ** 2).mean(-1)
        all_cost.append((1 + 0.035 * (j - 2)) * loss + 0.015 * (j - 2))
        coefs.append(np.pad(b, ((0, 0), (0, 4 - j))))
    use = all_cost[1] < all_cost[0]
    best = np.where(use, all_cost[1], all_cost[0])
    b = np.where(use[:, None], coefs[1], coefs[0])
    size = np.array([sum((t[0] != -1 for t in p)) for p in prog])
    return ((best + 0.25) * (1.0 + 0.065 * size) - 0.25, b)


def knots(feat):
    # Thresholds derived from observed paths, not from the physical parameter range.
    out = [(-1, 0.0, -1.0, x) for x in [0.005, 0.025, 0.06, 0.12, 0.24, 0.5, 1.0, 2.0]]
    for k, ds, qs in [(0, (-1.0, 1.0), np.linspace(0.1, 0.9, 9)), (1, (-1.0, 1.0), [0.5]), (2, (1.0,), [0.05, 0.65])]:
        values = np.quantile(feat[k], qs)
        for v in values:
            for d in ds:
                for b in [0.16, 0.52, 1.6] if k == 0 else [0.5, 2.0, 6.0]:
                    out.append((k, d, float(d * v), b))
    return out


def evaluate(feat, ps, y):
    losses, b = fit_all(feat, ps, y)
    return sorted(zip(losses, ps, b), key=lambda r: r[0])


def refine(programs, scale):
    yield from programs
    for p in programs:
        for i, (c, d, t, b) in enumerate(p):
            changes = [(t, b * np.exp(step * scale)) for step in (-1.0, 1.0)]
            if c != -1:
                changes.extend(((t + step * scale * (0.12 if c == 0 else 0.04), b) for step in (-1.0, 1.0)))
            for ti, bi in changes:
                yield (p[:i] + ((c, d, ti, bi),) + p[i + 1:])


def distinct(rows, n):
    picked = []
    seen = set()
    for row in rows:
        key = tuple(sorted(((c, d, round(t, 3)) for c, d, t, b in row[1])))
        if key not in seen:
            picked.append(row[1])
            seen.add(key)
            if len(picked) >= n:
                break
    return picked


def predict(feat, rows):
    x = response(feat, [r[1] for r in rows])
    return np.einsum('cnk,ck->cn', x, np.array([r[2] for r in rows]))


def grow(x, y):
    """Start from single primitives. Child expressions depend on observed errors."""
    f = inputs(x)
    atoms = knots(f)
    simple = evaluate(f, [(a,) for a in atoms], y)
    constant = next((r for r in simple if r[1][0][0] == -1))
    active = distinct([r for r in simple if r[1][0][0] >= 0], 5)
    pool = simple
    trace = [float(constant[0]), float(simple[0][0])]
    for depth in (2, 3):
        children = list(dict.fromkeys((tuple(sorted(p + (a,))) for p in active for a in atoms if a[:3] not in [t[:3] for t in p])))
        trials = evaluate(f, children, y)
        active = distinct(trials, 4)
        pool = sorted(pool + trials, key=lambda r: r[0])
        trace.append(float(pool[0][0]))
    beam = distinct(pool, 5)
    for scale in (0.56, 0.4, 0.28, 0.18, 0.12, 0.08, 0.05, 0.025):
        cand = list(dict.fromkeys(refine(beam, scale)))
        rr = evaluate(f, cand, y)
        beam = distinct(rr, 5)
    best = rr[0]
    trace.append(float(best[0]))
    assert best[0] <= trace[0] + 1e-07
    return (best, constant, trace)


def committee(x, y, bank):
    # Independent provisional one-step fits, never supplied a completed attenuation law.
    f = inputs(x)
    fits = evaluate(f, [(t,) for t in knots(f)], y)
    rows = []
    seen = set()
    for r in fits:
        key = r[1][0][:2]
        if key not in seen:
            seen.add(key)
            rows.append(r)
    rows += fits[:5]
    return predict(inputs(bank), rows)


def as_dict(row):
    loss, p, b = row
    return dict(terms=[list(map(float, t)) for t in p], drive=b.tolist(), cost=float(loss))
