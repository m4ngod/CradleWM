"""Contract checks, no model performance or test choices."""
from run18 import *
def check(c,g):
    fs=sequence(c,g)
    assert len(fs)==11
    z=np.empty((3,0,2))
    for j in (2,3):np.testing.assert_allclose(fs[j](z),fs[0](z),atol=1e-7)
    rng=np.random.default_rng([18813,ord(c),g])
    for t in (0,1,2,8,32):
        u=rng.uniform(-1,1,(127,t,2))
        y=np.stack([f(u) for f in fs])
        assert y.shape==(11,len(u),5) and np.isfinite(y).all()
        for i,f in enumerate(fs):
            np.testing.assert_allclose(f(u[:3]),y[i,:3],atol=1e-8)
        np.testing.assert_allclose(y[g%2],y[8],atol=1e-9)
        if t==8:
            assert (abs(y[3]-y[0]).max(0)>1e-6).sum()==1
            effects=[deviation(y[i],y[j]) for i,j in ((2,0),(3,0),(4,0),(5,0),(9,0),(9,1),(10,6))]
            assert min(effects)>1e-3
    return effects
if __name__=='__main__':
    print(verify(True))
    for c in 'abcd':print(c,np.round(np.mean([check(c,g) for g in range(8)],0),4))

