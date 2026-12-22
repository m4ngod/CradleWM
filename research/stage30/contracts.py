"""Interface and calibration checks only. No scoring and no outcome-conditioned filtering."""
import sys
from run30 import *
from legacy import make_bank
from revision import conditional,memory
def interface(g):
    verify(g)
    from learner import SD
    rng=np.random.default_rng(300131)
    u=rng.uniform(-.23,.23,(14,8,2));x=rng.uniform(-1,1,(256,8,2))
    W=make_bank(u,False);H=W[W[:,3]!=0]
    assert np.max(abs(conditional(x,H,np.zeros((len(H),2)))-memory(x,H)))<1.e-12
    assert np.max(abs(conditional(u,H,rng.normal(0,.15,(len(H),2)))))<1.e-12
    for f in range(6 if g=='main' else 3):
        for j in range(12 if g=='main' else 8):
            base=device(g,f)(j,0)(u)[0]
            assert np.max(abs(linear(u)@solve(linear(u),base,0)-base))<1.e-9
            for mode in range(3):
                fn=device(g,f)(j,mode)
                assert np.max(abs(fn(u)[0]-base))<1.e-9
                a=fn(x)[0]
                assert a.shape==(len(x),8,5) and np.isfinite(a).all()
                assert np.allclose(a[:2],fn(x[:2])[0],rtol=0,atol=1.e-12)
                alt=x.copy();alt[:,:4]=0.
                assert np.allclose(fn(alt)[0][:,4:],a[:,4:],rtol=0,atol=1.e-12)==(mode!=1)
    print('PASS shape, finite, calibration equality, physical modes, batch reset and parent law recovery',g)
if __name__=='__main__':interface(sys.argv[1])

