"""Acquisition choice is separated from observing a response."""
import numpy as np
from learner import fit,cv

def err(x,y):
    a=np.abs(x-y)
    return .58*a.mean((-1,-2,-3))+.42*a[..., -1,:].mean((-1,-2))

def statistics(p,q,y):
    def d(x):return x[...,0,-3:,:]-x[...,1,-3:,:]
    w=d(q)-d(p)
    z=(w*(d(y)-.5*(d(p)+d(q)))).sum((-1,-2))/np.maximum(1e-10,.06*np.sqrt(2*(w*w).sum((-1,-2))))
    gain=err(p,y)-err(q,y)
    return z,gain

def choose(p,q,u,y,pools,shadow):
    # Dimensions are replay, possible query, two histories, time, sensors.
    x=pools.reshape(-1,8,2)
    def predict(m):return m.rollout(x).reshape(*pools.shape[:-1],5)
    a,b=predict(p),predict(q)
    d=(a[:,:,0,-3:]-a[:,:,1,-3:])-(b[:,:,0,-3:]-b[:,:,1,-3:])
    s=(abs(d).mean((-1,-2))+.45*abs(a-b).mean((-1,-2,-3)))/(.35+(abs(a)+abs(b)).mean((-1,-2,-3)))
    dist=((pools[:,:,:,:,None,:]-u.transpose(1,0,2))**2).mean((3,5))
    cover=dist.min(-1).mean(-1)+.4*((pools[:,:,0]-pools[:,:,1])**2).mean((-1,-2))
    # Four virtual three-path instruments at S. A real three-path readout at R or X.
    # Jackknife alternatives at R/X only predict possible truths, never replace models.
    idx=np.arange(len(u))
    folds=np.split(idx,4) if shadow else [idx[idx!=k] for k in idx]
    aa,bb=[np.stack([predict(fit(m.spec,u[i],y[i])) for i in folds]) for m in (p,q)]
    left,right=(aa,bb) if shadow else (a[None],b[None])
    # Test the sign of an advantage per unit of model disagreement.
    # A useful pair can disprove the leading model and represents the whole pool
    # under independent readout perturbations of either hypothesis.
    div=err(left,right).mean(0)
    scale=div.mean(1,keepdims=True)
    def est(z):return (err(left,z)-err(right,z)).mean(0)
    bias=cv(p.spec,u,y)-cv(q.spec,u,y)
    g0=est(a)
    g1=est(b)
    counter=-g0 if bias>0 else g1
    variance=np.zeros_like(div)
    for z in (a,b,*aa,*bb):
        score=est(z)
        variance+=(score/np.maximum(.00001,div)-score.mean(1,keepdims=True)/np.maximum(.00001,scale))**2
    variance/=2+len(aa)+len(bb)
    # Noise floor prevents chasing tiny discrepancies. Reward a credible reversal.
    criterion=variance+(.025/(.005+div))**2-.12*np.clip(counter/(scale+.03),-2,2)
    ids=dict(active=criterion.argmin(1),random=np.zeros(len(a),int),
             cover=cover.argmax(1),legacy=s.argmax(1))
    return ids,(a,b,left,right,scale,div,bias)

def grade(ctx,choice,obs):
    a,b,left,right,scale,div,bias=ctx
    rows=np.arange(len(a))
    i=rows,choice
    z,gain=statistics(a[i],b[i],obs)
    raw=(err(left[:,rows,choice],obs)-err(right[:,rows,choice],obs)).mean(0)
    calibrated=raw*scale[:,0]/np.maximum(1.e-8,div[i])
    return dict(score=calibrated,z=z,gain=gain,gate=(z>1.645)&(gain>.02),
                classic=np.minimum(z/1.645,gain/.02),prior=np.full(len(a),bias),
                predicted=scale[:,0]*np.sign(bias),optimistic=scale[:,0])
