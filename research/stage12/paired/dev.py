"""Synthetic sanity check. Run python -B paired/dev.py with one BLAS thread."""
import time
import numpy as np
import __init__ as P

def make(g,kind):
    u,v=g.normal(size=2)
    def f(a,b):
        return (1.4+.4*u)*a-1.7*b+1.1*np.sin(2.5*(a+b))+(1.8+v)*a*b
    def response(x):
        z=f(x[:,:,2],x[:,:,0])
        if kind==0:return 2.5*z.mean(1)
        if kind==1:return 2*z[:,-1]*x[:,-1,1]-.5*z[:,-2]
        if kind==2:return np.zeros(len(x))
        raise ValueError(kind)
    xs,xt,test=[g.uniform(-1,1,(n,8,3)) for n in (48,48,256)]
    ys=f(xs[:,-1,0],xs[:,-1,1])+g.normal(0,.35*np.sqrt(2),48)
    yt=response(xt)+g.normal(0,.35*np.sqrt(2),48)
    return (xs,ys,xt,yt),test,response(test)

def run():
    g=np.random.default_rng(52731)
    times=[]
    for k in range(3):
        demos=[make(g,k)[0] for i in range(8)]
        rows=[]
        for j in range(4):
            row,test,y=make(g,k)
            t=time.perf_counter()
            m=P.fit(demos,*row)
            times.append(time.perf_counter()-t)
            p,q=m.zero(test),m.predict(test)
            assert np.isfinite([p,q]).all()
            assert np.allclose(m.predict(test[:1]),q[:1],rtol=0,atol=1e-10)
            assert np.allclose(m.zero(test[:17]),p[:17],rtol=0,atol=1e-10)
            if j==0:
                # Alter all new target histories and labels; zero must be invariant.
                alt=P.fit(demos,*row[:2],-row[2],np.zeros(48))
                assert np.allclose(alt.zero(test),p,rtol=0,atol=1e-11)
                surf=m.surface
                z=surf.embed(test[:3])
                a,b=test[:3,-1,0],test[:3,-1,1]
                d=((np.column_stack((a,b))[:,None]-surf.knots)**2).sum(2)
                direct=surf.offset+np.exp(-.5*d/surf.width**2)@surf.weights
                assert np.allclose(direct,z[:,21,22],rtol=0,atol=1e-10)
            rows.append((abs(y).mean(),abs(p-y).mean(),abs(q-y).mean()))
        result=np.mean(rows,0)
        print(k,'zero response, historical, adapted MAE:',np.round(result,4))
        if k<2:assert max(result[1:])<result[0]
    print('Mean fit seconds',round(np.mean(times),4),'features',P._features(surf,test[:1]).shape[1])

if __name__=='__main__':run()
