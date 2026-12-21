"""Single-device, input-output identification using only the current record."""
import numpy as np


# AR order, number of input taps, input features, feedback penalty,
# drive penalty, transient. All values fixed before prospective evaluation.
_GRID = (
    (1, 1, 2, .08, .04, False),
    (1, 1, 2, .55, .14, False),
    (1, 1, 5, .16, .07, False),
    (1, 1, 9, .10, .04, False),
    (1, 1, 9, .48, .20, False),
    (1, 1, 21, .12, .08, False),
    (1, 2, 9, .28, .09, False),
    (2, 1, 2, .16, .06, False),
    (2, 1, 9, .19, .06, False),
    (2, 2, 9, .22, .08, False),
    (2, 2, 9, .68, .25, False),
    (3, 2, 5, .45, .15, False),
    (1, 1, 9, .18, .09, True),
    (2, 1, 5, .28, .10, True),
    (0, 6, 5, .00, .26, False),
)


def _features(u):
    a,b=u[...,0],u[...,1]
    # Center cubic terms on their linear projections under a uniform command.
    z=np.stack([a,b,a*b,.60*a*a,.60*b*b,.72*a*(a*a-.6),
                .72*b*(b*b-.6),.72*a*(b*b-1/3),.72*b*(a*a-1/3)],axis=-1)
    theta=np.arange(12)*np.pi/12
    p=u@np.stack((np.cos(theta),np.sin(theta)))
    return np.concatenate((z,.40*(np.tanh(1.65*p)-1.16*p)),axis=-1)


def _lag(z,j):
    if j==0:
        return z
    a=np.zeros_like(z)
    if j<z.shape[1]:
        a[:,j:]=z[:,:-j]
    return a


def _exogenous(features,taps,d,transient):
    n,h,_=features.shape
    cols=[_lag(features[...,:d],k) for k in range(taps)]
    cols.append(np.full((n,h,1),.25))
    if transient:
        t=np.arange(h)
        cols.append(np.broadcast_to(np.stack([t==0,t==1,.80**t],axis=1),(n,h,3)))
    return np.concatenate(cols,axis=-1)


def _train(features,y,spec):
    order,taps,d,lam,mu,transient=spec
    extra=_exogenous(features,taps,d,transient)
    x=np.concatenate([_lag(y,k+1) for k in range(order)]+[extra],axis=-1)
    x=x.reshape(-1,x.shape[-1])
    pen=np.r_[np.full(order*5,lam),
              np.repeat(mu*(1.+np.arange(taps))**1.45,d),.14,
              np.full(3 if transient else 0,.25)]
    w=np.linalg.solve(x.T@x+np.diag(pen),x.T@y.reshape(-1,5))
    # Multiplying the kth lag matrix by alpha**k scales every companion
    # eigenvalue by alpha, including complex oscillatory modes.
    if order:
        companion=np.concatenate((w[:order*5],np.eye(order*5,(order-1)*5)),axis=1)
        rho=max(abs(np.linalg.eigvals(companion)))
        if rho>.987:
            w[:order*5]*=np.repeat((.987/rho)**np.arange(1,order+1),5)[:,None]
    return w


def _predict(features,w,spec,bound):
    order,taps,d,_,_,transient=spec
    n,h,_=features.shape
    z=_exogenous(features,taps,d,transient)@w[order*5:]
    if order==0:
        return np.clip(z,-bound,bound)
    x=np.zeros((n,order*5))
    for t in range(h):
        z[:,t]=np.clip(z[:,t]+x@w[:order*5],-bound,bound)
        if order>1:
            x[:,5:]=x[:,:-5].copy()
        x[:,:5]=z[:,t]
    return z


def _limit(y):
    return np.maximum(.8,2.5*np.max(abs(y),axis=(0,1)))


class Estimate:
    def __init__(self,offset,bound,items):
        self.offset=offset
        self.bound=bound
        self.items=items

    def rollout(self,u):
        f=_features(np.asarray(u,dtype=float))
        return self.offset+sum(a*_predict(f,w,s,self.bound) for a,w,s in self.items)


def fit(u,y,r):
    """Fit on reset readings and observed trajectories of a single system."""
    u,y,r=[np.asarray(x,dtype=float) for x in (u,y,r)]
    n=len(u)
    if n<2 or u.shape!=(n,8,2) or y.shape!=(n,8,5) or r.shape!=(4,5):
        raise ValueError('Expected >=2 eight-step experiments and four reset readings')
    offset=r.mean(axis=0)
    y=y-offset
    z=_features(u)
    scores=np.zeros(len(_GRID))
    folds=min(3,n)
    for k in range(folds):
        val=np.arange(n)%folds==k
        train_y=y[~val]
        bound=_limit(train_y)
        for i,spec in enumerate(_GRID):
            w=_train(z[~val],train_y,spec)
            e=abs(_predict(z[val],w,spec,bound)-y[val])
            scores[i]+=(.55*e.mean()+.45*e[:,-3:].mean())*val.sum()/n
    ids=np.argsort(scores,kind='stable')[:5]
    best=scores[ids[0]]
    weights=np.exp((best-scores[ids])/max(.007,.115*best))
    weights/=weights.sum()
    items=[(a,_train(z,y,_GRID[i]),_GRID[i]) for a,i in zip(weights,ids)]
    return Estimate(offset,_limit(y),items)
