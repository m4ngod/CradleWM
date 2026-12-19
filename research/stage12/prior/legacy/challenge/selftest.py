"""Run from this directory using python -B selftest.py, only development groups."""
import numpy as np
import worlds as w


def test():
    samples, order_effects, all_noise, scale_signs = [], [], [], []
    support, shifted = [], []
    ix = np.array([6, 5, 0, 7, 1, 3, 2, 4])
    for g in range(10000, 10128):
        records = w.make(g)
        expected = w.make(g)
        assert len(records) == 5
        assert tuple(d['name'] for d in records) == w._NAMES
        magnitudes, changes, signs = [], [], []
        for j, d in enumerate(records):
            x, y, e = d['x'], d['y'], d['noise']
            assert set(d) == {'name', 'x', 'y', 'noise'}
            assert x.shape == (512, 8, 3) and y.shape == e.shape == (512,)
            assert len(np.unique(x.reshape(512, -1), axis=0)) == 512
            assert np.max(abs(x)) <= 1.
            for key in ('x', 'y', 'noise'):
                assert np.array_equal(d[key], expected[j][key])
                assert np.isfinite(d[key]).all()
            # Remove all other histories to test independence from unused labels.
            for sl in [slice(0, 192), slice(192, 208), slice(208, 464), slice(464, 512)]:
                assert np.allclose(w._response(g, j, x[sl]), y[sl])
            assert (j == 4) == bool(np.all(y == 0.))
            if j < 4:
                signs.append(w._stream(g, j, 1).choice([-1., 1.]))
                magnitudes.append(np.mean(y[208:464]**2)**.5)
                changes.append(np.mean(abs(w._response(g, j, x[:, ix]) - y)))
            support.append(x[:464])
            shifted.append(x[464:])
            all_noise.append(e)
        samples.append(magnitudes)
        scale_signs.append(signs)
        order_effects.append(changes)
    assert np.max(np.abs(np.mean(scale_signs, axis=0))) < .35
    avg = np.mean(samples, axis=0)
    assert np.all((avg >= 3.8) & (avg <= 5.2))
    assert np.all(np.mean((np.array(samples) > 3.) & (np.array(samples) < 6.), axis=0) > .94)
    change = np.array(order_effects)
    assert np.max(change[:, :2]) < 1.e-10 and np.min(change[:, 2:]) > .35
    assert abs(np.std(all_noise) - .35 * np.sqrt(2.)) < .005
    assert abs(np.mean(all_noise)) < .005
    for data, correlated in [(support, False), (shifted, True)]:
        z = np.concatenate(data)
        assert np.max(abs(z.mean(axis=0))) < .02
        assert np.max(abs((z*z).mean(axis=0) - 1/3)) < .02
        c = np.mean(z[:, 1:] * z[:, :-1])
        assert c > .2 if correlated else abs(c) < .01
    print('Passed 128 development groups.')


if __name__ == '__main__':
    test()
