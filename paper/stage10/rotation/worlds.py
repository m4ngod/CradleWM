"""Holdout for continuously rotating latent directions. Expose labels to the evaluator only."""
import numpy as np

__all__ = ["make"]
_SEED = 52617201
_NAMES = ("flux", "clutch", "detuning", "stable")
_SCALE = (6.525, 7.015, 8.392, 0.)


def _rng(g, j, k):
    return np.random.default_rng([_SEED, g, j, k])


def _directions(rng):
    a, b, c = rng.permutation(3)
    theta = rng.uniform(0., 2.*np.pi)
    q = np.zeros(3)
    q[a], q[b] = np.cos(theta), np.sin(theta)
    return q, c


def _raw(x, law, rng):
    if law == 3:
        return np.zeros(len(x)), np.zeros(3)
    q, c = _directions(rng)
    u = x @ q
    if law == 0:
        width = rng.uniform(.22, .45)
        flux = u / np.sqrt(width**2 + u**2)
        return np.mean(x[:, :, c] * flux, axis=1), q
    if law == 1:
        radius = rng.uniform(.12, .37)
        speed = np.diff(u, axis=1)
        loss = np.hypot(radius, speed) - radius
        return np.mean(x[:, 1:, c] * loss, axis=1), q
    assert law == 2
    center = rng.uniform(.35, .49)
    linewidth = rng.uniform(.26, .39)
    power = linewidth**2 / (linewidth**2 + (u - center)**2)
    baseline = linewidth**2 / (linewidth**2 + center**2)
    return np.mean(power, axis=1) - baseline, q


def _signal(g, j, x):
    raw, q = _raw(x, j, _rng(g, j, 1))
    rng = _rng(g, j, 2)
    scale = rng.choice([-1., 1.]) * rng.uniform(4.25, 4.75)
    return raw * (_SCALE[j] * scale), q


def make(g):
    out = []
    for j, name in enumerate(_NAMES):
        x = _rng(g, j, 0).uniform(-1., 1., size=(512, 8, 3))
        x[464:] = np.sign(x[464:]) * np.abs(x[464:])**1.65
        y, q = _signal(g, j, x)
        noise = _rng(g, j, 3).normal(0., .35 * np.sqrt(2.), len(x))
        out.append(dict(name=name, x=x, y=y, noise=noise, q=q))
    return out
