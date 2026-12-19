"""Validate the evaluator without opening official groups."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import worlds as w


def selftest():
    manifest = Path(__file__).with_name('lock.json')
    if manifest.exists():
        for f, digest in json.loads(manifest.read_text()).items():
            assert sha256(manifest.with_name(f).read_bytes()).hexdigest() == digest
    levels, noise_sds = [], []
    for g in range(10000, 10128):
        d = w.make(g)
        repeat = w.make(g)
        assert list(d) == ['source', 'target', 'altered', 'control']
        assert [len(v) for v in d.values()] == [4, 4, 4, 2]
        assert [c['name'] for c in d['control']] == ['stable', 'plain']
        audit = w.curves(g, w._GRID)
        assert audit.shape == (4, len(w._GRID))
        np.testing.assert_allclose(audit.mean(1), 0., atol=1e-12)
        np.testing.assert_allclose(audit.std(1), 1., atol=1e-12)
        assert np.max(abs(np.corrcoef(audit)-np.eye(4))) < .999
        rms = []
        for role, cases in d.items():
            for j, c in enumerate(cases):
                assert set(c) == {'name', 'x', 'y', 'noise'}
                x, y, e = (c[k] for k in ('x', 'y', 'noise'))
                assert x.shape == (512, 8, 3) and y.shape == e.shape == (512,)
                assert np.unique(x.reshape(512,-1),axis=0).shape == (512,24)
                assert np.max(abs(x)) <= 1.
                for key in ('x', 'y', 'noise'):
                    assert np.array_equal(c[key], repeat[role][j][key])
                    assert np.isfinite(c[key]).all()
                noise_sds.append(e.std())
                rms.append(np.sqrt(np.mean(y[208:464]**2)))
                if role == 'source':
                    _, _, i, _, gain = w._inputs(g, j, 0)
                    v = w.curves(g, x[:,:,i].ravel())[j].reshape(512,8)
                    np.testing.assert_allclose(y, gain*np.sqrt(8.)*v.mean(1))
                if role == 'target':
                    tx = d['altered'][j]
                    for key in ('x', 'noise'):
                        assert np.array_equal(c[key], tx[key])
                        assert not np.shares_memory(c[key], tx[key])
                    assert c['name'] == tx['name'] == d['source'][j]['name']
                    assert not np.allclose(c['y'], tx['y'])
                    assert not np.array_equal(c['x'], d['source'][j]['x'])
                    _, _, i, k, gain = w._inputs(g, j, 1)
                    def f(v):
                        return w.curves(g, v.ravel())[j].reshape(v.shape)
                    np.testing.assert_allclose(y, gain*w._outer(x[:,:,i], x[:,:,k], j, f))
        levels.append(rms)
    mean = np.mean(levels, axis=0)
    print('RMS by position:', mean.round(3))
    assert mean[12] == 0.0
    assert np.all((mean[mean > 0.] > 3.) & (mean[mean > 0.] < 6.))
    assert abs(np.mean(noise_sds) - .35*np.sqrt(2.)) < .005
    print('Development groups 10000-10127 passed.')


if __name__ == '__main__':
    selftest()
