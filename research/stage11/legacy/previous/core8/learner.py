"""CradleWM stage 8. Learner only. No generator, test labels, or mechanism ID."""
from dataclasses import dataclass
import numpy as np

SD=.35*np.sqrt(2.)
# This committee concerns changes to a calibrated world model, hence a null prior.
def alarm(y):
    y=np.asarray(y)/SD
    return bool(np.max(np.abs(y))>4.25 or y@y>len(y)+5*np.sqrt(2*len(y))+10)

def unit(q):
    return q / np.maximum(1e-12,np.linalg.norm(q,axis=-1,keepdims=True))

def axes(m):
    i=np.arange(m)+.5
    z=i/m
    a=i*(np.pi*(3-np.sqrt(5)))
    r=np.sqrt(1-z*z)
    return np.stack([np.cos(a)*r,np.sin(a)*r,z],-1)

def around(centres,radius):
    # Tangential local proposals, recomputed around directions favored by readings.
    c=unit(centres)
    u=unit(np.cross(c,np.eye(3)[np.argmin(abs(c),axis=1)]))
    v=np.cross(c,u)
    ang=np.arange(8)*np.pi/4
    return unit(c[:,None]+radius*(u[:,None]*np.cos(ang)[None,:,None]+
                                     v[:,None]*np.sin(ang)[None,:,None])).reshape(-1,3)

T=np.arange(7,-1,-1)
M=np.array([np.power(r,T) for r in (.0,.55,.86,1.)])
M=unit(M)
H=M[1:]
def features(X,dirs):
    # Scalar stream z and a dictionary of recursively computable temporal features.
    # No reliance on the original coordinate labels. Batch axes (directions,paths,t).
    z=(X.reshape(-1,3)@dirs.T).T.reshape(len(dirs),len(X),8)
    d=np.diff(z,axis=-1,prepend=0.)
    a=np.abs(z)
    s=z@M.T
    e=(z*z)@H.T
    t=z[...,-1:]
    c=np.cumsum(z,axis=2)
    hi=np.maximum(z-.45,0.)
    lo=np.maximum(-z-.45,0.)
    return np.concatenate([
        np.ones_like(t)*.75,s,z*.33,
        (z*z-.25)@M.T,e*.5,a@H.T,(a*z)@H.T,
        hi@H.T,lo@H.T, np.abs(d)@H.T*.55,
        (z[...,1:]*z[...,:-1])@H[:,1:].T*.68,
        s*s*.4,s*t*.64,np.tanh(1.9*s)*.45,
        (s[...,1:]-t)*.25,
        np.max(z,axis=2,keepdims=True),np.min(z,axis=2,keepdims=True),
        np.max(c,axis=2,keepdims=True)*.45,np.min(c,axis=2,keepdims=True)*.45,
        np.max(a,axis=2,keepdims=True),np.sum(d*d,axis=2,keepdims=True)*.16,
    ],axis=2)

def evidence(F,y):
    # Integrate over scale with a common weak regularizer. Lower is better.
    K=F@F.transpose(0,2,1)
    K+=.24*np.eye(len(y))
    w=np.linalg.solve(K,np.broadcast_to(y,(len(K),len(y)))[...,None])
    cost=np.linalg.slogdet(K)[1]+(len(y)+2)*np.log(1.+(y@w).ravel())
    return cost,(F.transpose(0,2,1)@w)[...,0]

@dataclass
class Model:
    q: np.ndarray
    coef: np.ndarray
    prob: np.ndarray
    def components(self,X):
        return np.sum(features(X,self.q)*self.coef[:,None,:],axis=-1)
    def __call__(self,X):
        return self.prob@self.components(X)

def fit(X,y,mode='learn'):
    q=axes(72) if mode!='raw' else np.eye(3)
    cost,coef=evidence(features(X,q),y)
    if mode=='learn':
        for rad in (.16,.067,.028):
            seed=[]
            for k in np.argsort(cost):
                if not seed or np.max(abs(q[seed]@q[k]))<np.cos(rad*1.5):
                    seed.append(k)
                if len(seed)==3: break
            new=around(q[seed],rad)
            l,w=evidence(features(X,new),y)
            cost=np.r_[cost,l]; coef=np.vstack([coef,w]); q=np.vstack([q,new])
    ix=cost.argsort()[:12]
    p=np.exp((cost[ix[0]]-cost[ix])/3.)
    return Model(q[ix],coef[ix],p/p.sum())

class Transfer:
    """Keep source directions/response only. Fit the new gain on paid observations.
    In-sample explained energy selects a blend before external review."""
    def __init__(self,X,y,cold,source):
        self.cold,self.source=cold,source
        p=source(X)
        self.gain=float(p@y/(p@p+.5))
        err=np.sum((self.gain*p-y)**2)
        # Reuse only when at least half of the observed energy is explained.
        self.mix=float(np.clip((1.-err/(y@y+1e-9)-.50)*2.5,0.,.95))
    def __call__(self,X):
        return self.mix*self.gain*self.source(X)+(1-self.mix)*self.cold(X)

def geometry(X):
    flat=X.reshape(len(X),-1)
    f=np.c_[flat,X.mean(1)*3,np.abs(X).mean(1)*2,
            X[:,-1],np.diff(X,axis=1).std(axis=1),np.ones(len(X))]
    K=f@f.T
    return K/np.mean(K.diagonal())

def shrink(C,i):
    col=C[:,i].copy()
    C-=np.outer(col,col)/(C[i,i]+.06)

def acquire(pool,measure,budget,policy='active'):
    ids=[]; vals=[]
    C=geometry(pool)
    def ask(k):
        vals.append(measure(k)); ids.append(int(k))
        shrink(C,k)
    for i in range(8):ask(i)
    # A null committee has zero disagreement, so deliberately probe untested histories.
    while len(ids)<budget:
        count=min(8,budget-len(ids))
        model=None
        if (policy=='active' and len(ids)>=16 and alarm(vals)) or policy=='disagree':
            model=fit(pool[ids],np.array(vals))
            pred=model.components(pool)
            mu=model.prob@pred
            disag=model.prob@((pred-mu)**2)
            F=features(pool,model.q[:1])[0]
            A=F[ids]
            S=np.linalg.inv(A.T@A+.24*np.eye(A.shape[1]))
            D=F@S@F.T
        for t in range(count):
            scores=C.diagonal().copy()
            if model is not None and t%4!=3:
                def scale(z):return z/(1.e-8+np.mean(z))
                scores=scale(D.diagonal())+.32*scale(disag)+.18*scale(scores)
            if policy=='random': scores=-np.arange(len(pool),dtype=float)
            if policy=='disagree': scores=disag.copy()
            scores[ids]=-np.inf
            i=int(np.argmax(scores))
            if model is not None: shrink(D,i)
            ask(i)
    return ids,np.array(vals)

