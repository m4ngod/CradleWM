"""Contract tests only. Never train a learner or select examples here."""
import run17 as rt
from freeze import verify
import numpy as np,sys
from pathlib import Path

def validate(code,g):
    seq=rt.sequence(code,g)
    rng=np.random.default_rng([20261220,g,ord(code)])
    zeros=np.empty((1,0,2))
    start=np.stack([f(zeros)[0] for f in seq])
    np.testing.assert_allclose(start[0],start[2],atol=1e-7)
    np.testing.assert_allclose(start[0],start[3],atol=1e-7)
    for t in [0,1,8,32]:
        u=rng.uniform(-1.,1.,(128,t,2))
        y=np.stack([f(u) for f in seq])
        assert y.shape==(9,128,5) and np.isfinite(y).all()
        np.testing.assert_allclose(y[7],y[g%2],atol=1e-8)
        for i,f in enumerate(seq):
            np.testing.assert_allclose(f(u[-3:]),y[i,-3:],atol=1e-8)
        if t==8:
            dy=np.abs(y[3]-y[0]).max(0)
            assert (dy>1e-7).sum()==1
            assert np.max(abs(y[8]-y[1]))>.001
            assert np.min([abs(y[k]-y[0]).mean() for k in [2,3,4,5,8]])>.001
            impacts=np.array([abs(y[k]-y[0]).mean() for k in [2,3,4,5,8]])
    return impacts

if __name__=="__main__":
    print(verify(True))
    for code in "abcd":
        results=np.array([validate(code,g) for g in range(8)])
        print(code,results.min(0).round(4),results.mean(0).round(4))

