"""Induce scalar register programs from within-fold transition residuals.

Each instruction is either a conditional jump, hold, write or update. A
postorder representation lets the interpreter batch independent rollouts.
The last coordinate is the previous register. All other inputs are supplied
by the caller. Training uses proxy states, execution has no residual input.
"""
import numpy as np


def shape(op):
    """Topology including operand support and read/write behavior, no constants."""
    return [[node[0], [j for j, v in enumerate(node[1]) if v != 0.0], *node[3:]]
            for node in op["code"]]


def _compile(op):
    code = op["code"]
    return (np.asarray([a[1] for a in code], dtype=float).T,
            np.array([a[2] for a in code]),
            [(i, a[3], a[4]) for i, a in enumerate(code) if a[0] == "if"])


def _step(program, x, u, z):
    w, bias, jumps = program
    values = np.column_stack((x, u, z)) @ w + bias
    for j, left, right in jumps:
        values[:, j] = np.where(values[:, j] <= 0., values[:, left], values[:, right])
    return np.clip(values[:, -1], -3., 3.)


def step(op, x, u, z):
    """Execute one cycle for a batch, with scalar register z initially zero."""
    return _step(_compile(op), x, u, z)


def design(ops, X, U):
    """Recompute all training or rollout features from a reset per trajectory."""
    n, t = X.shape[:2]
    out = np.empty((n, t, len(ops)))
    for j, op in enumerate(ops):
        program = _compile(op)
        z = np.zeros(n)
        for i in range(t):
            z = _step(program, X[:, i], U[:, i], z)
            out[:, i, j] = z
    return out


def _fit(raw, state, discrete):
    y = state.ravel()
    old = np.zeros_like(state)
    old[:, 1:] = state[:, :-1]
    a = np.column_stack((raw, old.ravel()))
    n, d = a.shape
    mu = a.mean(0)
    sd = np.maximum(a.std(0), .12)
    x = (a - mu) / sd
    # Axis tests compete with an oblique separator and its innovation direction.
    dirs = np.eye(d)
    w = np.linalg.solve(x.T @ x + 3. * np.eye(d),
                        x.T @ np.column_stack((y, y - a[:, -1])))
    dirs = np.column_stack((dirs, w))
    projections = x @ dirs
    code = []
    minimum = max(4, (n + 14) // 15)

    def emit(row):
        code.append(row)
        return len(code) - 1

    def grow(idx, depth):
        m = len(idx)
        t = y[idx]
        p = a[idx, -1]
        error = ((t - t.mean()) ** 2).sum()
        holding = ((t - p) ** 2).sum()
        base = min(error, holding)
        if base > .03 and depth < (3 if discrete else 2) and m >= 2 * minimum:
            vals = projections[idx]
            order = vals.argsort(axis=0, kind="stable")
            sorted_vals = np.take_along_axis(vals, order, 0)
            # Each child competes between a new write and retaining the old
            # register. This permits a branch triggered only by state change.
            cut = slice(minimum - 1, m - minimum)
            k = np.arange(minimum, m - minimum + 1)[:, None]
            st = t[order]
            sums = np.cumsum(st, axis=0)[cut]
            sq = np.cumsum(st * st, axis=0)[cut]
            keep = np.cumsum((st - p[order]) ** 2, axis=0)[cut]
            left = np.minimum(sq - sums ** 2 / k, keep)
            right = np.minimum(t @ t - sq - (t.sum() - sums) ** 2 / (m - k), holding - keep)
            gain = base - left - right
            gain[np.diff(sorted_vals, axis=0)[cut] < 1e-7] = -np.inf
            pos, j = divmod(int(gain.argmax()), gain.shape[1])
            if gain[pos, j] > max(.09 * base, .24):
                h = pos + minimum
                threshold = .5 * (sorted_vals[h - 1, j] + sorted_vals[h, j])
                coef = dirs[:, j] / sd
                lo = grow(idx[order[:h, j]], depth + 1)
                hi = grow(idx[order[h:, j]], depth + 1)
                return emit(["if", coef.tolist(), float(-mu @ coef - threshold), lo, hi])
        if holding <= error * 1.04 and np.any(p):
            return emit(["hold", np.eye(d)[-1].tolist(), 0.])
        if discrete or error < .01:
            return emit(["write", [0.] * d, float(t.mean())])
        # Shrink leaves toward a constant. A surviving self-edge yields an
        # update while an erased edge gives an independent write.
        z = x[idx]
        z = z - z.mean(0)
        v = np.linalg.solve(z.T @ z + np.eye(d) * 4., z.T @ (t - t.mean()))
        v[np.abs(v) < .055] = 0.
        v /= sd
        v[-1] = np.clip(v[-1], -.98, .98)
        b = t.mean() - a[idx].mean(0) @ v
        return emit(["update" if v[-1] else "write", v.tolist(), float(b)])

    grow(np.arange(n), 0)
    return {"code": code}


def induce(X, U, R):
    """Infer up to three small executable programs on fitting trajectories only."""
    n, t = X.shape[:2]
    if n * t < 4:
        return []
    raw = np.column_stack((X.reshape(n * t, -1), U.reshape(n * t, -1)))
    target = R.reshape(n * t, -1)
    target = target - target.mean(0)
    _, basis = np.linalg.eigh(target.T @ target)
    states = []
    for axis in basis.T[::-1][:2]:
        q = target @ axis
        if q.std() < 1e-8:
            continue
        q *= np.sign(axis[np.argmax(np.abs(axis))]) / q.std()
        if not states:
            # Induce an ordered two-level register by one-dimensional Lloyd
            # iterations. A continuous register competes on the same data.
            threshold = 0.
            for _ in range(5):
                low = q <= threshold
                threshold = .5 * (q[low].mean() + q[~low].mean())
            states.append((np.where(low, -1., 1.), True))
        states.append((np.clip(q, -3., 3.), False))
    result = []
    for a, discrete in states:
        op = _fit(raw, a.reshape(n, t), discrete)
        z = design([op], X, U).ravel()
        if z.std() > .02 and op not in result:
            result.append(op)
    return result
