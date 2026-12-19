"""Run from the exam directory via python -B check.py."""
import numpy as np
from __init__ import make

def run():
    rg = np.random.default_rng(931742)
    data = rg.uniform(-1, 1, size=(4096, 8, 3))
    prefix = data[:127].copy()
    prefix[:, -1, :2] = data[127:254, -1, :2]
    strength, errors, novelty, effects = [], [], [], []
    def polynomial(x):
        a, b = x[:, -1, :2].T
        return np.column_stack([a**i*b**(d-i) for d in range(4) for i in range(d+1)])
    design = polynomial(data)
    for g in range(16):
        group = make(g)
        assert isinstance(group, list) and len(group) == 14
        altered = data[:127].copy()
        altered[:, :-1] = data[127:254, :-1]
        for j, (row, duplicate) in enumerate(zip(group, make(g))):
            assert isinstance(row, tuple) and len(row) == 4
            yy = []
            for idx, (op, op2) in enumerate(zip(row, duplicate)):
                y = op(data)
                assert y.shape == (len(data),) and np.isfinite(y).all()
                assert op(data[:0]).shape == (0,)
                assert op(data[:1]).shape == (1,)
                np.testing.assert_allclose(op(data[39:40]), y[39:40], rtol=0, atol=1e-12)
                np.testing.assert_allclose(op2(data[:127][::-1]), y[:127][::-1], rtol=0, atol=1e-12)
                if not idx:
                    np.testing.assert_allclose(op(prefix), y[127:254], rtol=0, atol=1e-12)
                if j == 13:
                    assert not np.any(y)
                yy.append(y)
            if j == 13: continue
            strength.append(np.sqrt(np.mean(np.square(yy), axis=1)))
            effects.append([np.std(op(altered) - y[:127]) for op, y in zip(row[1:3], yy[1:3])])
            novelty.append(abs(np.corrcoef(yy[1], yy[2])[0, 1]))
            if j < 12:
                for trial in range(5):
                    a = rg.choice(len(data), size=48, replace=False)
                    obs = yy[0][a]+rg.normal(0, .495, size=48)
                    phi = design[a]
                    beta = np.linalg.solve(phi.T@phi+.025*np.eye(phi.shape[1]), phi.T@obs)
                    pred = design@beta
                    errors.append(np.sqrt(np.mean((pred-yy[0])**2))/np.std(yy[0]))
    s = np.asarray(strength)
    print('rms min median max', np.percentile(s, [0, 50, 100], axis=0))
    print('prefix sensitivity minima', np.min(effects, axis=0))
    print('max absolute apparatus correlation', max(novelty))
    print('relative RMSE quartiles from cubic OLS with ridge 0.025', np.percentile(errors, [25,50,75,95]))
    assert np.min(s) > .5 and np.min(effects) > .2 and max(novelty) < .95
    assert np.percentile(errors, 95) < .45

if __name__ == '__main__':
    run()
