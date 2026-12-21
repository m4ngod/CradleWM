import run24 as r
import numpy as np
if __name__=='__main__':
    r.verify('design')
    rng=np.random.default_rng(266666)
    for c in r.FAMS:
        for j in range(8):
            u=rng.uniform(-1,1,(40,32,2))
            outputs=[]
            for f in r.env(c,j):
                y,h=f(u)
                assert y.shape==(40,32,5) and h.shape==(40,32)
                assert np.isfinite(y).all() and np.isfinite(h).all()
                for t in (1,2,7,8,13,31):
                    a,b=f(u[:,:t])
                    np.testing.assert_allclose(y[:,:t],a,rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(h[:,:t],b,rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(f(u[:1])[0],y[:1],rtol=1e-12,atol=1e-12)
                outputs.append((y,h))
            np.testing.assert_allclose(outputs[0][1],outputs[1][1],rtol=1e-12,atol=1e-12)
            assert not np.allclose(outputs[0][1],outputs[2][1])
            assert not np.allclose(outputs[0][0],outputs[1][0])
        print('Verified shapes, reset, prefixes and target distinctions',c)
