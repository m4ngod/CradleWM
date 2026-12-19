"""Run from the kit root with python -B -m neural.test. Synthetic data only."""
from time import perf_counter
from . import fit,_init,_run,_Packed
import numpy as np

def gradient():
    rng=np.random.default_rng(9319)
    words=[(),(1,), (3,4,2), (1,0), (2,3,0,4,1), (0,)*8, (3,4,2)]
    p=_init(891,h=3,kind=np.float64)
    plan=_Packed(words)
    w=rng.uniform(0.,1.,len(words))
    t=rng.normal(size=len(words)),w/w.sum()
    loss,d=_run(plan,p,t)
    assert abs(loss-.5*np.sum(t[1]*(_run(plan,p)-t[0])**2))<1e-10
    maxerr=0.
    for param,a in zip(p,d):
        for i in np.ndindex(a.shape):
            old=param[i]
            e=1e-5
            param[i]=old+e
            upper=_run(plan,p,t)[0]
            param[i]=old-e
            lower=_run(plan,p,t)[0]
            param[i]=old
            maxerr=max(maxerr,abs((upper-lower)/(2*e)-a[i]))
    assert maxerr<1.e-7,maxerr
    print('grad max error',maxerr)

def toy():
    rng=np.random.default_rng(98152)
    def sample(n,lo,hi):
        return [tuple(rng.integers(0,5,size=rng.integers(lo,hi+1))) for _ in range(n)]
    def truth(w):
        state=0.
        for x in w:
            if x==0:state=-1.
            elif x==4:state=1.
        return state
    items=sample(768,0,16)+sample(12,17,32)
    clean=np.array(list(map(truth,items)))
    y=clean+rng.normal(0,.055,len(items))
    start=perf_counter()
    model=fit(items,y,702)
    elapsed=perf_counter()-start
    print('time',round(elapsed,3),'steps',model.steps,'selected',model.selected_step,'validation MAE',model.validation)
    test=sample(280,17,128)+[(),(0,)*128,(4,)*128]
    pred=model.predict(test)
    mae=np.mean(abs(pred-list(map(truth,test))))
    print('long MAE',mae)
    assert mae<.13
    assert model.predict([]).shape==(0,)
    assert np.allclose(model.predict(test[::-1])[::-1],pred,atol=2e-6)
    assert np.allclose(fit([(),()],[-1.,1.],3).predict([()]),0.,atol=.01)
    try:model.predict([(0,5)])
    except ValueError:pass
    else:raise AssertionError('invalid symbol not rejected')

if __name__=='__main__':gradient();toy()

