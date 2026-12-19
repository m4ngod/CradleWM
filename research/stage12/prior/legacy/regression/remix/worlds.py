"""Sealed, independently designed recombination challenge. Evaluator only."""
import numpy as np

_ROOT = 748318925
_NAMES = ('coupling', 'mismatch', 'cubic_drive', 'slip', 'stable')
_SCALE = (43.1, 3.82, 9.15, 2.09, 0.)
_SIGMA = .35*np.sqrt(2.)


def _commands(r):
    x = r.uniform(-1., 1., (512, 8, 3))
    x[464:] = np.sign(x[464:])*np.abs(x[464:])**.55
    return x


def _stroke(a, b):
    return (a[:, -1] - a[:, 0])*np.mean(b, axis=1)


def _preload(a, b):
    return np.mean(a, axis=1)*b[:, -1]


def _work(a, b):
    return (np.diff(a, axis=1)**2 * b[:, 1:]).mean(axis=1)


def _odd_loss(a):
    return (a**3).mean(axis=1)


def _response(x, j, order):
    a, b, c = (x[:, :, k] for k in order)
    if j == 0:
        return _stroke(a, b)*_preload(c, a)
    if j == 1:
        return np.abs(_work(a, b) - _odd_loss(c))
    if j == 2:
        return _stroke(a, b**3)
    if j == 3:
        return _work(a-b, c)
    if j == 4:
        return np.zeros(len(x))
    raise ValueError(j)


def make(g):
    """Generate one independent group. Reserve groups 0 through 31 for scoring."""
    if not isinstance(g,(int,np.integer)) or g<0:
        raise ValueError(g)
    cases = []
    for j, name in enumerate(_NAMES):
        r = np.random.default_rng([_ROOT, int(g), j])
        x = _commands(r)
        order = r.permutation(3)
        gain = _SCALE[j] * r.choice([-1.,1.]) * r.uniform(4.2,4.8)
        y = gain * _response(x, j, order)
        noise = r.normal(0., _SIGMA, len(x))
        cases.append(dict(name=name, x=x, y=y, noise=noise))
    return cases
