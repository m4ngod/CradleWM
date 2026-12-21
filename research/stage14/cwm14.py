"""One sensor contract. No task IDs, simulator imports, score labels or source lookup."""
from dataclasses import dataclass
import numpy as np
from baselines import incumbent

# All supplied primitives are enumerated here. No hidden list of target laws.
RAW = tuple(("x", j) for j in range(3))
POINT = ("abs", "square", "bend")
CROSS = ("plus", "minus", "times")
TEMP = ("delay", "step", "slow", "sum", "peak")
GATES = ("write",)
SIZES = (1, 2, 4, 7, 10)
NOISE = .35 * 2**.5


def depth(e):
    return 0 if e[0] == "x" else 1 + max(map(depth, e[1:]))


def has_memory(e):
    return e[0] in TEMP + GATES or (e[0] != "x" and any(map(has_memory, e[1:])))


def stream(e, x, memo):
    if e in memo:
        return memo[e]
    k = e[0]
    if k == "x":
        return x[:, :, e[1]]
    a = stream(e[1], x, memo)
    if len(e) == 3:
        b = stream(e[2], x, memo)
    if k == "abs":
        v = np.abs(a)
    elif k == "square":
        v = a*a
    elif k == "bend":
        v = np.tanh(2*a)
    elif k == "plus":
        v = (a+b)*.70710678
    elif k == "minus":
        v = (a-b)*.70710678
    elif k == "times":
        v = a*b
    elif k in ("delay", "step"):
        v = np.column_stack((np.zeros(len(a)), a[:, :-1]))
        if k == "step":
            v = a-v
    elif k == "sum":
        v = a.cumsum(axis=1)
    elif k == "peak":
        v = np.maximum.accumulate(a, axis=1)
    elif k in ("write", "slow"):
        v = np.zeros_like(a)
        last = np.zeros(len(a))
        for t in range(a.shape[1]):
            last = (np.where(a[:, t] > 0, b[:, t], last) if k == "write"
                    else .65 * last + a[:, t])
            v[:, t] = last
    else:
        raise ValueError(k)
    memo[e] = np.clip(v, -12., 12.)
    return memo[e]


def columns(x, keys):
    memo = {}
    z = []
    for mode, expr in keys:
        v = stream(expr, x, memo)
        z.append(v[:, -1] if mode == "end" else v.mean(axis=1))
    return np.column_stack(z)


def expand(parents, atoms):
    for p in parents:
        for k in POINT + TEMP:
            yield (k, p)
        for a in atoms:
            if p == a:
                continue
            for k in CROSS + GATES:
                yield (k, p, a)
            yield ("write", a, p)


def features(xs):
    return [(m, e) for e in xs for m in ("end", "mean")]


def normalized(z):
    z = z-z.mean(0)
    return z/np.maximum(np.linalg.norm(z, axis=0), 1.e-7)


@dataclass
class Formula:
    keys: tuple
    gain: np.ndarray
    bias: float

    def __call__(self, x):
        return columns(x, self.keys) @ self.gain + self.bias

    def export(self):
        return dict(keys=self.keys, gain=self.gain.tolist(), bias=self.bias)

    @staticmethod
    def restore(record):
        def nest(t):
            return tuple(map(nest, t)) if isinstance(t, (tuple, list)) else t
        return Formula(nest(record["keys"]), np.array(record["gain"]), record["bias"])


def regress(z, y, keys):
    mu = z.mean(0)
    std = np.maximum(z.std(0), 1.e-6)
    zz = (z-mu)/std
    w = np.linalg.solve(zz.T @ zz + .9*np.eye(z.shape[1]), zz.T @ (y-y.mean()))/std
    return Formula(tuple(keys), w, float(y.mean()-mu @ w))


def paths(z, y, keys):
    """A single sparse-regression path for each admissible set of streams."""
    a = normalized(z)
    residual = y-y.mean()
    ids = []
    for i in range(min(max(SIZES), len(keys))):
        score = abs(a.T @ residual)
        score[ids] = -1
        j = int(score.argmax())
        if score[j] <= 1.e-8:
            break
        ids.append(j)
        fit = regress(z[:, ids], y, [keys[j] for j in ids])
        residual = y-fit.bias-z[:, ids] @ fit.gain
        if i+1 in SIZES:
            yield fit


def build(x, y, random_parents=False):
    # The first layer exists before any measurements. Later nodes are generated
    # from a residual score or, for the control, a data-independent shuffle.
    rng = np.random.default_rng(14021)
    atoms = list(RAW)
    layer = list(dict.fromkeys(expand(atoms, atoms)))
    used = set(atoms + layer)
    all_nodes = atoms + layer
    for step in range(2):
        keys = features(all_nodes)
        z = columns(x, keys)
        approx = list(paths(z, y, keys))
        residual = y - (approx[min(1, len(approx)-1)](x) if approx else y.mean())
        a = normalized(columns(x, features(layer)))
        score = (np.abs(a.T @ residual) + .3*np.abs(a.T @ (y-y.mean()))).reshape(-1,2).max(1)
        order = rng.permutation(len(layer)) if random_parents else np.argsort(-score, kind="stable")
        parents = [layer[j] for j in order[:6]]
        layer = list(dict.fromkeys(e for e in expand(parents, atoms + parents[:2]) if e not in used))
        used.update(layer)
        all_nodes.extend(layer)
    return all_nodes


def fit_pool(x, y, random_parents=False, transfer=()):
    nodes = build(x, y, random_parents)
    keys = features(nodes)
    z = columns(x, keys)
    blocks = {
        "function": [i for i, (_, e) in enumerate(keys) if e[0] in POINT + ("x",) and depth(e) <= 1],
        "inputs": [i for i, (_, e) in enumerate(keys) if depth(e) <= 1 and not has_memory(e)],
        "memory": [i for i, (_, e) in enumerate(keys) if depth(e) <= 1],
        "grow": list(range(len(keys))),
    }
    out = []
    for family, ids in blocks.items():
        for fit in paths(z[:, ids], y, [keys[i] for i in ids]):
            out.append((family, fit))
    if transfer:
        out.append(("reuse", regress(columns(x, transfer), y, transfer)))
    return out


def acquire(pool, ask, active=True):
    """The last twelve fitting histories are random validation examples in both arms."""
    ids = list(range(24))
    y = np.array([ask(i) for i in ids])
    next12 = list(range(24, 36))
    log = dict(redirect=False, disagreement=0.)
    if active:
        candidates = fit_pool(pool[:18], y[:18])
        ranked = sorted(candidates, key=lambda f: np.mean((f[1](pool[18:24])-y[18:])**2))
        committee = []
        for tag, formula in ranked:
            if formula.keys not in [f.keys for f in committee]:
                committee.append(formula)
                if len(committee) == 6:
                    break
        if committee:
            available = np.r_[24:36, 48:192]
            preds = np.stack([p(pool[available]) for p in committee])
            std = preds.std(axis=0)
            log["disagreement"] = float(np.mean(std))
            if std.mean() > NOISE*.5:
                log["redirect"] = True
                next12 = list(map(int, available[np.argsort(-std, kind="stable")[:12]]))
    tail = next12 + list(range(36, 48))
    return ids+tail, np.r_[y, [ask(i) for i in tail]], log


def zero(x):
    return np.zeros(len(x))


def propose(x, y, rx, *, controls=False, source=(), wrong=()):
    """Freeze proposals, topology and review predictions before review labels."""
    prior = incumbent.fit(x, y)
    scores = {}
    proposals = {}
    records = {}
    pool = fit_pool(x[:36], y[:36], transfer=source)

    def select(name, options):
        # Validation is used only for selection. Refit numeric weights, not graphs.
        def loss(item):
            tag, f = item
            r = f(x[36:])-y[36:]
            return float(np.mean(r*r) + .012*len(f.keys) + .015*sum(depth(k[1]) for k in f.keys))
        if not options:
            return
        tag, f = min(options, key=loss)
        scores[name] = loss((tag, f))
        final = regress(columns(x, f.keys), y, f.keys)
        proposals[name] = final
        records[name] = dict(tag=tag, program=final.export(), score=scores[name],
                             composite=any(depth(e) >= 2 for _,e in f.keys),
                             memory=any(has_memory(e) for _,e in f.keys))

    select("cwm", pool)
    if controls:
        select("flat", [(k,f) for k,f in pool if k not in ("grow","reuse")])
        select("cold", [(k,f) for k,f in pool if k != "reuse"])
        select("random", fit_pool(x[:36], y[:36], random_parents=True))
        other = [(k,f) for k,f in pool if k != "reuse"]
        if wrong:
            other.append(("wrong", regress(columns(x[:36], wrong), y[:36], wrong)))
        select("wrong", other)
    names = ["cwm", "flat", "cold", "random", "wrong"] if controls else ["cwm"]
    prepared = {k:f(rx) for k,f in proposals.items()}
    old = prior.full(rx)
    used = False

    def decide(ry):
        nonlocal used
        if used:
            raise RuntimeError("Review already consumed")
        used = True
        if np.shape(ry) != (16,) or not np.all(np.isfinite(ry)):
            raise ValueError("Invalid review")
        b = incumbent.duel(old, np.zeros(16), ry)
        base = prior.full if b else zero
        result, info = {}, {}
        for k in names:
            ok = k in prepared and bool(incumbent.duel(prepared[k], old if b else np.zeros(16), ry))
            result[k] = proposals[k] if ok else base
            info[k] = dict(records.get(k, {}), accepted=ok,
                           deployed=records[k]["tag"] if ok else prior.info["full"] if b else "zero")
        info["prior"] = dict(accepted=bool(b), selected=prior.info["full"],
                             route=prior.info.get("route"), alarm=bool(prior.info["alarm"]))
        return result, info
    return decide, prior


def histories(u, n):
    x = np.array(u, dtype=float, copy=True)
    if x.shape != (n,8,3) or not np.isfinite(x).all() or np.max(abs(x)) > 1:
        raise ValueError("Expected histories in [-1,1] with 8 steps and 3 channels.")
    return x


def learn(pool, review_x, observe, *, prior_program=None, controls=False,
          active=True, wrong_program=None):
    """Observe an index in 0..191 for fitting or 192..207 for review, exactly once.
    prior_program is an optional previously accepted Formula. Default is cold.
    """
    pool, rx = histories(pool, 192), histories(review_x, 16)
    if len(np.unique(np.concatenate((pool,rx)).reshape(208,-1),axis=0)) != 208:
        raise ValueError("Expected disjoint histories")
    seen = []
    def ask(i):
        if i in seen:
            raise RuntimeError("Repeated request")
        seen.append(i)
        v = float(observe(int(i)))
        if not np.isfinite(v):
            raise ValueError("Nonfinite reading")
        return v
    ids, y, audit = acquire(pool, ask, active)
    def terms(program):
        return () if program is None else program.keys
    finish, prior = propose(pool[ids], y, rx, controls=controls,
                            source=terms(prior_program), wrong=terms(wrong_program))
    if controls:
        import baselines
        compare = baselines.prepare(pool[ids], y, rx, prior=prior)
    ry = np.asarray([ask(i) for i in range(192,208)])
    assert len(seen)==64 and seen[:48]==ids
    funcs, log = finish(ry)
    audit.update(log, requested=seen)
    if controls:
        funcs.update(compare(ry))
        return funcs, audit
    return funcs["cwm"], audit

