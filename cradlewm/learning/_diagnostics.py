"""Fixed-budget pilot, direct tests and confirmation of the largest violation."""
import numpy as np
from ..guarded.channels import SD
from ._commands import code, diff

CUT = np.array([12.2, 8.2, 12.2])


def plan_tests(cfg, y):
    # An additive 4-tap probe and a two-letter categorical residual select contrasts.
    words = cfg['words']
    x = cfg['x'][:20]
    idx = code(x)
    pilot = diff(y)
    A = np.eye(4)[words].reshape(256, 16)
    B = np.eye(16)[np.arange(256) % 16]
    U = np.column_stack([A, 0.85 * B])
    X = U[idx[:, 0]] - U[idx[:, 1]]
    f = U @ (X.T @ np.linalg.solve(X @ X.T + 0.22 * np.eye(20), pilot))
    m, e = (cfg['m'], cfg['e'])

    def rank(z, reuse, eq):
        z = np.abs(z @ eq)
        benefit = z / max(z.max(), 0.9)
        return np.argsort(-(benefit - 0.2 * reuse), kind='stable')
    rm = rank(f[m], cfg['pm'], [1.0, -1.0])
    re = rank(f[e], cfg['pe'], [1.0, -1.0, -1.0, 1.0])

    def take(data, ordr, n, group):
        # Penalize overlaps to sample different continuations and prefixes.
        kept = []
        seen = set()
        blocks = set()
        for limit in (0, 1, 3):
            for k in ordr:
                if len(kept) == n:
                    break
                if k in kept:
                    continue
                g = group(data[k])
                if limit == 0 and g in blocks:
                    continue
                if limit <= 1 and seen.intersection(data[k]):
                    continue
                kept.append(k)
                seen.update(data[k])
                blocks.add(g)
        assert len(kept) == n
        return words[data[kept]].reshape(-1, 2, 4)
    a = take(m, rm, 6, lambda a: a[0] % 16)
    b = take(e, re, 3, lambda a: a[0] // 16)
    return (a, b)


def statistics(pilot, probe):
    assert pilot.shape == (20, 2) and probe.shape == (10, 2)
    m = diff(probe[:4]) / (SD * np.sqrt(2.0))
    e = diff(diff(probe[4:8]).reshape(2, 2)) / (2 * SD)
    o = (probe[8:].flatten() - pilot[:4, 0]) / (SD * np.sqrt(2.0))
    return np.array([m @ m, e @ e, o @ o])


def investigate(cfg, read):
    x = cfg['x'][:20]
    y = read(x)
    a, b = plan_tests(cfg, y)
    # Partners chosen in advance. Using the noisy earlier anchor values to choose
    # which anchors to repeat would invalidate the repeatability calibration.
    c = cfg['anchor']
    d = np.concatenate([a[:4], b[:4], c[:2]])
    r = read(d)
    stats = statistics(y, r)
    flag = stats > CUT
    target = int(np.argmax(stats / CUT)) if flag.any() else 3
    # A second, fresh experiment tests the most prominent failure mode.
    choices = [a[4:], b[4:], c[2:], cfg['x'][20:22]]
    last = choices[target]
    z = read(last)
    confirmation = None
    if target < 3:
        if target == 0:
            confirmation = float(np.sum(diff(z) ** 2) / (2 * SD ** 2))
        if target == 1:
            confirmation = float(np.square(diff(diff(z))) / (4 * SD ** 2))
        if target == 2:
            confirmation = float(np.sum((z.ravel() - y[4:8, 0]) ** 2) / (2 * SD ** 2))
    supported = bool(confirmation > [5.992, 3.842, 9.489][target]) if confirmation is not None else None
    meta = dict(stats=stats.tolist(), flags=flag.tolist(), target=target, confirmation=confirmation, supported=supported)
    return (np.concatenate([x, d, last]), np.concatenate([y, r, z]), meta)
