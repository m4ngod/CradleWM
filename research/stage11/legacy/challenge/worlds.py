"""Internal challenge. Only make(group) supplies examples to the evaluator."""
import numpy as np

__all__ = ["make"]
_SEED = 70153962
_NAMES = ("spot", "mixer", "slew", "rotor", "stable")
_SCALE = (21.06, 4.54, 2.60, 1.42, 0.)


def _stream(group, law, purpose):
    return np.random.default_rng([_SEED, group, law, purpose])


def _commands(rng):
    x = rng.uniform(-1., 1., (512, 8, 3))
    # A symmetric walk with reflecting walls retains uniform one-step marginals.
    # New trajectories use only their own random variates.
    for t in range(1, 8):
        u = x[464:, t-1, :] + .48 * x[464:, t, :]
        x[464:, t, :] = np.where(u > 1., 2.-u, np.where(u < -1., -2.-u, u))
    return x


def _signal(rng, law, x):
    ia, ib, _ = rng.permutation(3)
    a, b = x[:, :, ia], x[:, :, ib]
    if law == 0:
        width = rng.uniform(.29, .39)
        return (a * np.exp(-.5 * (a / width)**2)).mean(axis=1)
    if law == 1:
        phase = rng.uniform(2.6, 3.8)
        return np.sin(phase * (a * b)).mean(axis=1)
    if law == 2:
        radius = rng.uniform(.35, .55)
        speed = np.diff(a, axis=1)
        return np.log1p((speed / radius)**2).mean(axis=1) - np.log1p((.55 / radius)**2)
    if law == 3:
        retention = rng.uniform(.65, .86)
        angle = rng.uniform(2., 2.65)
        state = np.zeros(len(x))
        for t in range(8):
            state = retention * state + a[:, t]
        norm = np.sqrt((1. - retention**2) / (1. - retention**16))
        return np.sin(angle * norm * state)
    assert law == 4
    return np.zeros(len(x))


def _response(group, law, x):
    rng = _stream(group, law, 1)
    scale = rng.choice([-1., 1.]) * rng.uniform(4.2, 4.8) * _SCALE[law]
    return scale * _signal(rng, law, x)


def make(g):
    """Return four changing objects and one stable control in fixed order."""
    out = []
    for j, name in enumerate(_NAMES):
        x = _commands(_stream(g, j, 0))
        y = _response(g, j, x)
        noise = _stream(g, j, 2).normal(0., .35 * np.sqrt(2.), len(x))
        out.append(dict(name=name, x=x, y=y, noise=noise))
    return out
