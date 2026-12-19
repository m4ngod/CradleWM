"""Development checks only. Run python -B selftest.py from this directory."""
import numpy as np
import worlds as w


def test():
    rms, qs, noises, signs = [], [], [], []
    ordinary, stress = [], []
    idx = np.array([2, 7, 1, 3, 5, 6, 0, 4])
    for g in range(10000, 10128):
        cases = w.make(g)
        assert tuple(d['name'] for d in cases) == w._NAMES
        magnitudes = []
        for j, (d, repeat) in enumerate(zip(cases, w.make(g))):
            x, y, q, e = d['x'], d['y'], d['q'], d['noise']
            assert set(d) == {'name', 'x', 'y', 'noise', 'q'}
            assert x.shape == (512, 8, 3) and y.shape == e.shape == (512,)
            assert q.shape == (3,)
            for k in ('x', 'y', 'q', 'noise'):
                assert np.isfinite(d[k]).all() and np.array_equal(d[k], repeat[k])
            assert np.max(np.abs(x)) <= 1.
            assert len(np.unique(x.reshape(512, -1), axis=0)) == 512
            for sl in [slice(0, 192), slice(192, 208), slice(208, 464), slice(464, 512)]:
                raw, axis = w._signal(g, j, x[sl])
                assert np.allclose(y[sl], raw) and np.array_equal(axis, q)
            ordinary.append(x[:464])
            stress.append(x[464:])
            noises.append(e)
            if j == 3:
                assert np.all(q == 0.) and np.all(y == 0.)
                continue
            assert np.isclose(np.linalg.norm(q), 1.)
            assert np.count_nonzero(q) == 2
            a, b = np.flatnonzero(q)
            c = np.flatnonzero(q == 0.)[0]
            # Keep u and the third axis fixed while perturbing the hidden orthogonal direction.
            alt = x[:80].copy() * .6
            alt[:, :, a] -= .2 * q[b]
            alt[:, :, b] += .2 * q[a]
            assert np.allclose(w._signal(g, j, alt)[0], w._signal(g, j, .6 * x[:80])[0])
            flip = x.copy()
            flip[:, :, c] *= -1.
            assert np.allclose(w._signal(g, j, flip)[0], y if j == 2 else -y)
            changed = w._signal(g, j, x[:, idx])[0]
            assert np.allclose(y, changed) == (j != 1)
            qs.append(q)
            signs.append(w._rng(g, j, 2).choice([-1., 1.]))
            magnitudes.append(np.mean(y[208:464]**2)**.5)
        rms.append(magnitudes)
    mean = np.mean(rms, axis=0)
    assert np.all((mean >= 3.8) & (mean <= 5.2))
    assert np.all(np.mean((np.array(rms) >= 3.) & (np.array(rms) <= 6.), axis=0) > .90)
    assert abs(np.std(noises) - .35 * np.sqrt(2.)) < .005
    assert abs(np.mean(noises)) < .005 and abs(np.mean(signs)) < .18
    assert len(np.unique(qs, axis=0)) == 3 * 128
    assert np.max(abs(np.mean(np.square(qs), axis=0) - 1/3)) < .065
    assert abs(np.mean(np.square(ordinary)) - 1./3.) < .005
    assert abs(np.mean(np.square(stress)) - 1./4.3) < .005
    print('Passed 128 development groups.')


if __name__ == '__main__':
    test()
