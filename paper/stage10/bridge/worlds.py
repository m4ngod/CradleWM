"""Independent, paired local-transduction benchmark. Evaluator use only."""
import numpy as np

_SEED = 92709456
_FAMILIES = ('wave', 'snap', 'notch', 'relay')
_GRID = -1.0 + (np.arange(4096) + 0.5) / 2048.0
_SD = .35 * np.sqrt(2.0)


def _rng(g, j, stream):
    return np.random.default_rng([_SEED, int(g), j, stream])


def _raw(u, j, p, q, changed):
    if changed:
        # Different functions for the paired interventions, no source examples.
        if j == 0:
            return np.sin((7.2 + .65*p)*u + .5*q) + .38*np.cos(2.9*u)
        if j == 1:
            return np.tanh((4.3 + .5*p)*(np.abs(u - .10*q) - .47))
        if j == 2:
            return np.sin(6.4*u + p) * np.exp(-1.25*(u - .20*q)**2) - .11*u
        return np.tanh(6.1*(u + .21*p)) - .78*np.tanh(8*(u - .55 - .11*q))
    if j == 0:
        return np.cos((4.2 + .8*p)*u + 1.2*q) + .22*np.sin(7.5*u - .4) + .11*u
    if j == 1:
        r = (u - .33*p)/(.29 + .05*q)
        return r*np.exp(-.5*r*r)
    if j == 2:
        r = (u - .32*p)/(.235 + .047*q)
        return .35*u - np.exp(-.5*r*r)
    return .68*np.tanh(5.8*(u + .38 - .17*p)) + np.tanh(7.1*(u - .41 - .15*q))


def _curve(g, j, u, changed=False):
    p, q = _rng(g, j, 20 + int(changed)).uniform(-1., 1., size=2)
    ref = _raw(_GRID, j, p, q, changed)
    return (_raw(u, j, p, q, changed) - ref.mean()) / ref.std()


def curves(g, u):
    """Return four clean local functions, before outer signed gains. Audit only."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 1:
        raise ValueError('audit points must be a vector')
    return np.stack([_curve(g, j, u) for j in range(4)])


def _inputs(g, j, role):
    x = _rng(g, j, 4*role).uniform(-1., 1., size=(512, 8, 3))
    x[464:] = np.sign(x[464:])*np.abs(x[464:])**.55
    noise = _rng(g, j, 4*role+1).normal(0., _SD, size=512)
    rng = _rng(g, j, 4*role+2)
    i, k, _ = rng.permutation(3)
    gain = rng.choice([-1., 1.])*rng.uniform(4., 4.9)
    return x, noise, i, k, gain


def _outer(a, b, j, f):
    if j == 0:
        return np.sqrt(12.)*(a[:, -1]-a[:, 0])*f(b).mean(1)
    if j == 1:
        return np.sqrt(24.)*a.mean(1)*f(b[:, -1])
    da = np.diff(a, axis=1)
    if j == 2:
        return np.sqrt(105./16.)*((da**2)*f(b[:, 1:])).mean(1)
    return np.sqrt(21.)*(f(da)*b[:, 1:]).mean(1)


def _case(name, x, y, noise):
    return dict(name=name, x=x.copy(), y=y.copy(), noise=noise.copy())


def make(g):
    """Create a full group. Never expose names, signal or noise to the learner."""
    result = dict(source=[], target=[], altered=[], control=[])
    for j, name in enumerate(_FAMILIES):
        x, noise, i, _, gain = _inputs(g, j, 0)
        y = gain*np.sqrt(8.)*_curve(g, j, x[:, :, i]).mean(1)
        result['source'].append(_case(name, x, y, noise))
        x, noise, i, k, gain = _inputs(g, j, 1)
        for role in ('target', 'altered'):
            def f(u):
                return _curve(g, j, u, role == 'altered')
            y = gain*_outer(x[:, :, i], x[:, :, k], j, f)
            result[role].append(_case(name, x, y, noise))
    for j, name in enumerate(('stable', 'plain')):
        x, noise, i, k, gain = _inputs(g, j, 2)
        y = np.zeros(len(x)) if j == 0 else gain*np.sqrt(72.)*x[:, :, i].mean(1)*x[:, -1, k]
        result['control'].append(_case(name, x, y, noise))
    return result
