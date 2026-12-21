"""Basic contract checks. No test seed or learner evaluation."""
from run20 import curriculum,check,NAMES,sd,np
def verify_devices():
    check()
    for c in 'efgh':
        values=[]
        for g in range(8):
            seq=curriculum(c,g)
            d=dict(seq)
            assert sorted(d)==sorted(NAMES)
            assert set(v for v,f in seq[:4])==set('abcd')
            for t in (0,1,8,32):
                u=sd([207532,ord(c),g,t]).uniform(-1,1,(33,t,2))
                u.setflags(write=False)
                y={k:f(u) for k,f in seq}
                for k,v in y.items():
                    assert v.shape==(33,5) and np.isfinite(v).all()
                    np.testing.assert_allclose(d[k](u[:2]),v[:2],atol=1e-9)
                np.testing.assert_allclose(y['return'],y['abcd'[g%4]],atol=1e-9)
                if t==32:
                    for i,name in enumerate(NAMES):
                        if name=='return':continue
                        for b in NAMES[:i]:
                            if b!='return':assert np.max(abs(y[name]-y[b]))>1.e-5
                    values.extend(np.sqrt(np.mean(v*v)) for v in y.values())
        print(c,'PASS terminal RMS range',min(values),max(values))
if __name__=='__main__':verify_devices()

