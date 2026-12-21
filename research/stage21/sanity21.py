from run21 import *
if __name__=='__main__':
    for c in 'efgh':
        scale=[]
        for g in range(8):
            seq=curriculum(c,g)
            assert len(seq)==5 and set(x for x,v in seq)==set('ACDRN')
            u=np.random.default_rng([219991,ord(c),g]).uniform(-1,1,(128,32,2))
            for h in [0,1,8,32]:
                obs=[]
                for name,dev in seq:
                    y=dev(u[:,:h]);obs.append(y)
                    assert np.isfinite(y).all() and y.shape==(128,5)
                    np.testing.assert_allclose(y[:5],dev(u[:5,:h]),atol=1e-10,rtol=1e-10)
                    if h==8:scale.append(float(np.mean((y-y.mean(0))**2)**.5))
                if h==8:assert len({np.round(x,8).tobytes() for x in obs})==5
        print(c,sha(P/'worlds'/('panel_'+c+'.py')),min(scale),max(scale))
