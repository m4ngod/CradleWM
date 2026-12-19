"""Task adaptation of enumerative HOUDINI. NumPy only. See README.md."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import numpy as np

# A type is (list length, vector width). 0 marks a single tensor.
XTYPE, OUT = (8, 3), (0, 1)
EPOCHS = (12, 32, 64)
WIDTH = 8
PERMS = tuple(permutations(range(3)))
FOLDS = {
    'sum': np.ones(8),
    'last': np.eye(8)[-1],
    'first': np.eye(8)[0],
    'change': np.eye(8)[-1] - np.eye(8)[0],
    'decay': .65 ** np.arange(7, -1, -1),
}
FOLDS = {k: v / np.linalg.norm(v) for k, v in FOLDS.items()}


@dataclass(frozen=True)
class Op:
    tag: str
    src: tuple
    dst: tuple
    width: int = 0                         # positive for a neural call


def grammar():
    # Widths are monomorphic instantiations of the combinators.
    yield Op('window', XTYPE, (8, 9))
    yield Op('diff', XTYPE, XTYPE)
    yield Op('flatten', XTYPE, (0, 24))
    for d in (1, 3):
        for f in FOLDS:
            yield Op(f'fold[{f}]', (8, d), (0, d))
    for d in (3, 9):
        yield Op('map[mlp%d]' % d, (8, d), (8, 1), d)
    for d in (3, 24):
        yield Op('mlp%d' % d, (0, d), OUT, d)


@lru_cache(None)
def programs():
    """Expand the required output backwards. Only well-typed chains survive."""
    rules = tuple(grammar())

    def generate(required, space, holes):
        if required == XTYPE and holes == 0:
            yield ()
        if space > 0:
            for op in rules:
                if op.dst == required and bool(op.width) <= holes:
                    for prev in generate(op.src, space - 1, holes - bool(op.width)):
                        yield prev + (op,)

    return tuple(sorted(generate(OUT, 3, 1), key=len))


def expression(p):
    return ' . '.join(op.tag for op in reversed(p))


def _input(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1:] != XTYPE or not np.all(np.isfinite(x)):
        raise ValueError('Expected a finite batch of [8,3] histories')
    return x


def lower(p, x):
    """Compile a well-typed term to per-slot neural inputs and a linear fold."""
    for j, op in enumerate(p):
        tag = op.tag
        if op.width:
            if op.src[0] == 0:
                return x[:, None, :], np.ones(1)
            return x, FOLDS[p[j + 1].tag[5:-1]]
        if tag == 'window':
            z = np.pad(x, ((0, 0), (1, 1), (0, 0)))
            x = np.concatenate([z[:, i:i+8] for i in range(3)], axis=2)
        elif tag == 'flatten':
            x = x.reshape(len(x), 24)
        elif tag == 'diff':
            x = np.diff(x, axis=1, prepend=0.) / np.sqrt(2.)
        else:
            x = FOLDS[tag[5:-1]] @ x
    raise ValueError('A program needs one neural call')


def _weights(d):
    rng = np.random.default_rng(111074 + d)
    a = rng.normal(0, .95 / np.sqrt(d), size=(d+1, WIDTH))
    a[-1] = rng.normal(0, .60, WIDTH)
    b = rng.normal(0, .12, WIDTH)
    c = np.zeros(d+1)
    return np.concatenate([a.ravel(), b, c])


def _parts(w, d):
    sep = (d+1)*WIDTH
    return w[:, :sep].reshape(len(w), d+1, WIDTH), w[:, sep:sep+WIDTH], w[:, sep+WIDTH:]


def _prepare(x):
    return np.concatenate([x, np.ones(x.shape[:-1]+(1,))], axis=-1)


def forward(x, fold, w, target=None):
    # Batched program index, history index, list index, augmented input.
    n, t, k, d = x.shape
    features = x.reshape(n, t*k, d)
    a, b, c = _parts(w, d-1)
    h = np.tanh(features @ a)
    read = np.einsum('nth,nh->nt', h, b) + np.einsum('ntd,nd->nt', features, c)
    y = np.einsum('ntk,nk->nt', read.reshape(n, t, k), fold)
    if target is None:
        return y
    # Gradient of half mean squared loss w.r.t. all fresh neural weights.
    e = ((y-target)[:, :, None] * fold[:, None, :]).reshape(n, t*k) / t
    db = np.einsum('nt,nth->nh', e, h)
    dc = np.einsum('nt,ntd->nd', e, features)
    dh = e[:, :, None] * b[:, None, :] * (1. - h*h)
    da = features.swapaxes(1, 2) @ dh
    return np.concatenate([da.reshape(n, -1), db, dc], axis=1)


def _mapped(x, w):
    """The frozen network is evaluated at each position before the outer fold."""
    n, t, k, d = x.shape
    return forward(x.reshape(n, t*k, 1, d), np.ones((n, 1)), w).reshape(n, t, k, 1)


def tune(x, fold, y, steps):
    # Same initialization on every call, including the all-data refit.
    w = np.tile(_weights(x.shape[-1]-1), (len(x), 1))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for k in range(1, steps + 1):
        grad = forward(x, fold, w, y) + .001*w
        m *= .9
        m += .1*grad
        v *= .999
        v += .001*grad*grad
        w -= .045 * (m / (1-.9**k)) / (np.sqrt(v / (1-.999**k)) + 1.e-8)
        if k in EPOCHS:
            yield k, w.copy()


@dataclass
class Model:
    program: int
    w: np.ndarray
    shift: float
    gain: float
    reused: bool
    epoch: int
    cv_mse: float
    perm: int = 0
    adapter: object = None

    def predict(self, x):
        z, f = lower(programs()[self.program], _input(x)[..., PERMS[self.perm]])
        raw = _prepare(z)[None]
        w = self.w
        if self.adapter is not None:
            raw = _prepare(_mapped(raw, self.w[None]))
            w = self.adapter
        raw = forward(raw, f[None], w[None])[0]
        return self.shift + self.gain * raw

    def export(self):
        return dict(version='H11-enum-v1', program=int(self.program),
                    expression=expression(programs()[self.program]),
                    w=self.w.tolist(), shift=float(self.shift), gain=float(self.gain),
                    reused=bool(self.reused), epoch=int(self.epoch), cv_mse=float(self.cv_mse),
                    perm=int(self.perm), adapter=None if self.adapter is None else self.adapter.tolist())

    @classmethod
    def restore(cls, record):
        p = record['program']
        if record['version'] != 'H11-enum-v1' or record['expression'] != expression(programs()[p]):
            raise ValueError('Incompatible HOUDINI adaptation')
        return cls(p, np.array(record['w'], dtype=float), record['shift'], record['gain'],
                   record['reused'], record['epoch'], record['cv_mse'], record['perm'],
                   None if record['adapter'] is None else np.array(record['adapter'], dtype=float))


def _affine(z, y):
    # Calibrate only the final scalar, keeping the neural atom frozen.
    u = z - z.mean(axis=-1, keepdims=True)
    gain = (u * y).sum(axis=-1) / (np.square(u).sum(axis=-1) + .01)
    return y.mean(axis=-1) - gain * z.mean(axis=-1), gain


def fit(x, y, library=None):
    """Fit from labeled training contrasts only. The review set stays external."""
    x, y = _input(x), np.asarray(y, dtype=float)
    if y.shape != (len(x),) or len(x) < 6 or not np.all(np.isfinite(y)):
        raise ValueError('Need finite scalar training labels and at least six examples')
    if isinstance(library, dict):
        library = Model.restore(library)
    frozen = None if library is None else next(o.width for o in programs()[library.program] if o.width)
    groups = {}
    for i, p in enumerate(programs()):
        z, f = lower(p, x)
        groups.setdefault(z.shape[1:], []).append((i, _prepare(z), f))
    # Three equally sized validation folds interleaved after a deterministic shuffle.
    n = len(y)
    val = np.random.default_rng(1511).permutation(n)[:3*(n//3)].reshape(3, -1)
    train = np.stack([np.setdiff1d(np.arange(n), row) for row in val])
    mu = y[train].mean(axis=1)
    sd = y[train].std(axis=1).clip(.45)
    winners = []
    def try_tuning(indices, xh, fh, kind):
        b, _, k, dim = xh.shape
        def reshape(rows):
            return xh[:, rows].reshape(3*b, rows.shape[1], k, dim)
        tx, vx = reshape(train), reshape(val)
        fy = np.tile((y[train] - mu[:, None])/sd[:, None], (b, 1))
        folds = np.repeat(fh, 3, axis=0)
        for step, w in tune(tx, folds, fy, EPOCHS[-1]):
            raw = forward(vx, folds, w).reshape(b, 3, -1)
            err = raw * sd[:, None] + mu[:, None] - y[val]
            loss = (err*err).mean(axis=(1,2))
            j = int(np.argmin(loss))
            winners.append((float(loss[j]), indices[j], kind, step, 0))

    for (k,d), entries in groups.items():
        indices, z, f = zip(*entries)
        xh, fh = np.stack(z), np.stack(f)
        b = len(indices)
        if d == frozen:
            w = np.tile(library.w, (b, 1))
            # A fresh small neural head can be composed after a frozen module.
            try_tuning(indices, _prepare(_mapped(xh, w)), fh, 'adapter')
            # Permutations commute with every fixed prefix in this language.
            for perm, channels in enumerate(PERMS):
                ix = np.arange(d).reshape(-1, 3)[:, channels].ravel()
                prior = forward(xh[..., np.append(ix, d)], fh, w)
                shift, gain = _affine(prior[:, train], y[train])
                err = shift[:, :, None] + gain[:, :, None]*prior[:, val] - y[val]
                loss = (err*err).mean(axis=(1,2))
                j = int(np.argmin(loss))
                winners.append((float(loss[j]), indices[j], 'frozen', 0, perm))
        try_tuning(indices, xh, fh, 'fresh')
    risk, i, kind, epoch, perm = min(winners)
    z, f = lower(programs()[i], x[..., PERMS[perm]])
    zh, fh = _prepare(z)[None], f[None]
    adapter = None
    if kind == 'frozen':
        w = library.w.copy()
        shift, gain = _affine(forward(zh, fh, w[None])[0], y)
    else:
        shift, gain = float(y.mean()), max(float(y.std()), .45)
        if kind == 'adapter':
            zh = _prepare(_mapped(zh, library.w[None]))
        for _, weights in tune(zh, fh, (y-shift)[None]/gain, epoch):
            w = weights[0]
        if kind == 'adapter':
            adapter, w = w, library.w.copy()
    return Model(i, w, float(shift), float(gain), kind != 'fresh', epoch, risk, perm, adapter)


restore = Model.restore

