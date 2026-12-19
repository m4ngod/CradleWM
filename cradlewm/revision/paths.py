"""Challenge design with two nominal and two varied release pairs."""
import numpy as np

DT = 0.02
T = np.arange(41, dtype=np.float64)
W = np.ones(41)
W[[0, -1]] = .5


def _ramp(x):
    return .5 - .5 * np.cos(np.pi * np.clip(x, 0., 1.))


def _capacity(base, change):
    """Maximal scale in [0, 1.6] for each signed perturbation."""
    tol = 1.e-12
    lo = np.where(change < -tol, base / np.maximum(-change, tol), np.inf)
    hi = np.where(change > tol, (1.6 - base) / np.maximum(change, tol), np.inf)
    return np.minimum(lo, hi).min(axis=-1, keepdims=True)


def _cosines(rng):
    # Each signed lobe has the same discrete mass, even on fractional knots.
    def knots(lo, hi):
        return rng.uniform(lo, hi, (20, 1))

    def pulse(a, b):
        c = a + (b - a) * knots(.41, .59)
        y = _ramp((T-a)/(c-a)) - _ramp((T-c)/(b-c))
        return y / (y @ W)[:, None]

    onset = _ramp(T / knots(6.5, 9.))
    end = _ramp((T - 39.) / knots(5., 10.) + 1.)
    shape = onset - end
    level = (24. - .6 * (end @ W)) / (shape @ W)
    base = level[:, None] * shape + .6 * end
    split = knots(16., 24.)
    diff = pulse(knots(.2, 2.), split) - pulse(split, knots(37., 39.))
    signed = diff[:, None, :] * np.array([1., -1.])[None, :, None]
    # Vary the amplitudes independently. Randomize orientation separately below.
    base = base[:, None, :]
    return base + rng.uniform(.53, .94, (20, 2, 1)) * _capacity(base, signed) * signed


def _spline_matrix():
    # Uniform cubic B-splines with constant extension of both endpoint controls.
    # The six free interior controls are at t indices 2*39/9 through 7*39/9.
    x = np.minimum(T, 39.) * 9. / 39. - 1.
    k = np.arange(-2, 11)
    d = np.abs(x[:, None] - k)
    w = np.where(d < 1., (4. - 6.*d**2 + 3.*d**3)/6.,
                 np.maximum(2. - d, 0.)**3/6.)
    basis = w @ np.eye(8)[np.clip(k, 0, 7)]
    basis[0] = np.eye(8)[0]
    basis[39:] = np.eye(8)[7]
    return basis


B = _spline_matrix()
MASS = W @ B


def _transfer(rng):
    # Independent Latin-hypercube strata for terminal speed and displacement.
    def strata(lo, hi):
        return lo + (hi-lo) * (rng.permutation(20) + rng.random(20)) / 20.

    f = strata(.35, .85)
    area = strata(.31, .66)
    m = MASS[1:-1]
    level = (area/DT - MASS[-1]*f) / m.sum()
    # Independent random controls, projected to zero discrete mass. Of four
    # candidate pairs, keep the most distinct by RMS speed along the histories.
    z = rng.normal(size=(20, 4, 2, 6))
    z -= (z @ m)[..., None] / m.sum()
    base = level[:, None, None, None]
    interior = base + rng.uniform(.68, .97, (20, 4, 2, 1)) * _capacity(base, z) * z
    waves = interior @ B[:, 1:-1].T + f[:, None, None, None] * B[:, -1]
    strength = ((waves[:, :, 0] - waves[:, :, 1])**2).sum(axis=-1)
    return waves[np.arange(20), strength.argmax(axis=1)]


def review_pairs(seed):
    """Preserve the original four reserved design positions and their orientation."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 700, 0])))
    pairs = np.concatenate([_cosines(rng), _transfer(rng)])
    swap = rng.random(40) < .5
    pairs[swap] = pairs[swap, ::-1]
    return pairs[[0, 1, 20, 21]]
