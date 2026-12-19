"""Development checks only. Run from the stage11/ directory."""
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import houdini as h


def gradcheck():
    r = np.random.default_rng(5114)
    worst = 0.
    for d,k in [(3, 1), (9, 8), (24, 1), (1, 8)]:
        x = h._prepare(r.normal(size=(1,7,k,d)))
        f = r.normal(size=(1,k))
        y = r.normal(size=(1,7))
        w = h._weights(d)[None]
        grad = h.forward(x, f, w, y)
        def cost(a):
            return np.mean((h.forward(x, f, a) - y)**2) / 2
        for j in range(w.size):
            delta = np.zeros_like(w)
            delta[0, j] = 1.e-6
            est = (cost(w+delta) - cost(w-delta)) / 2.e-6
            worst = max(worst, abs(est - grad[0, j]))
    assert worst < 1.e-7, worst
    print("Max gradient discrepancy %.3g" % worst)


def typed():
    r = np.random.default_rng(5147)
    x = r.uniform(-1,1,(11,8,3))
    assert len(h.programs()) == 27
    count = 0
    for i, p in enumerate(h.programs()):
        ty = h.XTYPE
        for op in p:
            assert op.src == ty
            ty = op.dst
        assert ty == h.OUT
        z, _ = h.lower(p,x)
        d = z.shape[-1]
        for perm, channels in enumerate(h.PERMS):
            j = np.arange(d).reshape(-1, 3)[:, channels].ravel()
            q, _ = h.lower(p, x[...,channels])
            np.testing.assert_allclose(z[...,j], q, atol=1.e-12)
            atom = h._weights(d)
            for a in [None, h._weights(1)]:
                m = h.Model(i,atom,.3,1.2,True,12,0.,perm,a)
                restored = h.restore(json.loads(json.dumps(m.export(), allow_nan=False)))
                np.testing.assert_array_equal(m.predict(x), restored.predict(x))
                count += 1
    print("27 typed terms, 162 channel checks, %d JSON replay checks" % count)


def development():
    r = np.random.default_rng(2024)
    times, errors, reused = [], [], []
    for i in range(8):
        x = r.uniform(-1,1,(304,8,3))
        y = 6*np.tanh(2*x[...,0]).mean(axis=1)
        start = time.perf_counter()
        source = h.fit(x[:48], y[:48]+r.normal(0,.35*np.sqrt(2),48))
        t1 = time.perf_counter()-start
        e1 = abs(source.predict(x[48:])-y[48:]).mean()
        before = json.dumps(source.export(), allow_nan=False)
        x = r.uniform(-1,1,(304,8,3))
        y = -3*np.tanh(2*x[:,-1,1])
        noisy = y[:48]+r.normal(0,.35*np.sqrt(2),48)
        start = time.perf_counter()
        target = h.fit(x[:48], noisy, source)
        t2 = time.perf_counter()-start
        assert before == json.dumps(source.export(), allow_nan=False)
        if target.reused:
            np.testing.assert_array_equal(target.w, source.w)
        e2 = abs(target.predict(x[48:])-y[48:]).mean()
        cold = h.fit(x[:48], noisy)
        e3 = abs(cold.predict(x[48:])-y[48:]).mean()
        errors.append([e1,e2,e3])
        times.append([t1,t2])
        reused.append(target.reused)
    means = np.mean(errors,axis=0)
    print("Mean MAE (source, transfer, target fresh) mm", means)
    print("Frozen modules used",sum(reused),"/",len(reused))
    print("Mean fit times in seconds (source, transfer)",np.mean(times,axis=0))
    assert np.max(means) < .65 and sum(reused) >= 1


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions to verify')
    gradcheck()
    typed()
    development()

