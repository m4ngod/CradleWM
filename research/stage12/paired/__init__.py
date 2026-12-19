"""Paired GP baseline for three-channel histories; no solver or simulator imports."""
from dataclasses import dataclass
from itertools import permutations
import numpy as np

_SD = .35 * np.sqrt(2.)
_WIDTHS = np.array([.19, .30, .48, .74, 1.15, 1.9, 3.2])
_AB = np.array(list(permutations(range(3),2))).T

def _x(x):
    a = np.asarray(x, float)
    if a.ndim != 3 or a.shape[1:] != (8,3) or np.max(abs(a)) > 1.00000001 or not np.isfinite(a).all():
        raise ValueError("Expected histories in [-1,1] of shape (n,8,3)")
    return a

def _y(y, n):
    a = np.asarray(y, float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Expected n finite scalar observations")
    return a

@dataclass
class _Surface:
    knots: np.ndarray
    width: float
    offset: float
    weights: np.ndarray

    @classmethod
    def learn(cls, xs, ys):
        a = _x(xs)[:,-1,:2].copy()
        y = _y(ys,len(a))
        # Ordinary kriging with a common unknown constant. Choose the bandwidth
        # only on the source readings using the leave-one-out residual identity.
        d = ((a[:,None] - a[None])**2).sum(2)
        reg = _SD**2 / max(np.var(y), .55**2)
        K = np.exp(-.5*d[None]/_WIDTHS[:,None,None]**2)
        V = np.linalg.inv(K + reg*np.eye(len(y)))
        b = V.sum(-1)
        p = b / b.sum(1,keepdims=True)
        mu = p@y
        alpha = V@y - b*mu[:,None]
        diag = np.diagonal(V,axis1=1,axis2=2)-b*p
        j = np.argmin(np.mean((alpha/diag.clip(1.e-9))**2,axis=1))
        return cls(a, float(_WIDTHS[j]), float(mu[j]), alpha[j])

    def embed(self, a):
        # Cartesian matrix of pair evaluations, factored along the two inputs.
        v = a.reshape(len(a),-1)
        p = np.exp(-.5*((v[:,:,None]-self.knots[:,0])/self.width)**2)
        q = np.exp(-.5*((v[:,:,None]-self.knots[:,1])/self.width)**2)
        return (p*self.weights) @ q.swapaxes(1,2) + self.offset

def _flat(z):
    return z.reshape(len(z),-1)

def _features(f, x):
    # Fixed numerical feature map. There is no edit search or recompilation.
    n = len(x)
    T = f.embed(x)
    u,v = _AB
    i = 3*np.arange(8)[:,None]
    cur = T[:, i+u, i+v]
    back = (i-3).clip(0)
    one = T[:,i+u,back+v]
    two = T[:,back+u,i+v]
    prev = x[:,np.maximum(0,np.arange(8)-1)]
    # Linear and tensor-product views of the response, with fixed temporal pooling.
    m = np.concatenate((cur,one,two),2)
    context = np.concatenate((x,prev,abs(x)),axis=2)
    cross = (m[:,:,:,None]*context[:,:,None,:]).reshape(n,8,-1)
    D = np.concatenate((x,x*x,abs(x),m,m*m,m*abs(m),cross,
                        cur*cur[:,np.r_[0,:7]],cur*cur[:,:,::-1]),axis=2)
    ends = (cur[:,:,:,None]*x[:,None,-1:, :]).reshape(n,8,-1)
    # A second set of coordinates covers smoothed and differenced signals.
    projections=np.concatenate((x,.5*(x+prev),.5*(x-prev)),2)
    M=f.embed(np.concatenate((projections[:,-1,:],projections.mean(1)),1))
    support = np.stack((cur,one,two),axis=-1)
    pool = (support*np.linspace(-1,1,8)[None,:,None,None]).mean(1)
    pooled = np.column_stack((_flat(pool),_flat(support.max(1)),
                  _flat(support.min(1)),_flat(support.std(1))))
    avg = D.mean(1)
    calls = np.concatenate((_flat(T),avg,D[:,-1],D[:,0],
             D[:,1:].mean(1),D[:,1:].mean(1)-D[:,:-1].mean(1),
             ends.mean(1),_flat(x),_flat(x*x),_flat(cur),_flat(M),pooled),axis=1)
    return calls

@dataclass
class _Sparse:
    columns: np.ndarray
    weights: np.ndarray
    offset: float

    def mean(self, G):
        return G[:,self.columns]@self.weights+self.offset

def _sparse(G,y,budget):
    # A sparse sum of rank-one kernels. Conditional LOO selects path length.
    n=len(y)
    center=G.mean(0)
    scale=G.std(0).clip(.025)
    X=((G-center)/scale).T.copy(order='C')
    residual=y-y.mean()
    best=float(residual@residual/n)
    chosen=[]
    model=_Sparse(np.empty(0,dtype=int),np.empty(0),float(y.mean()))
    active=np.ones(len(X),bool)
    for step in range(budget):
        scores=np.abs(X@residual)*active
        j=int(scores.argmax())
        if scores[j] < 2.8*_SD*np.sqrt(n):break
        chosen.append(j)
        A=X[chosen]
        active &= np.abs(X@X[j])<.994*n
        M=np.linalg.solve(A@A.T + np.eye(len(A))*(.008*n), A)
        w=M@(y-y.mean())
        residual=y-y.mean()-A.T@w
        loo=residual/np.maximum(.08,1.-1./n-(A*M).sum(0))
        loss=np.mean(loo**2)*(1+4.*(step+1)/n)
        if loss<best:
            best=loss
            beta=w/scale[chosen]
            model=_Sparse(np.array(chosen),beta,float(y.mean()-center[chosen]@beta))
    return model

def _residual_features(G,x,p):
    # Device-conditional embedding plus raw temporal and polynomial covariates.
    idx=np.array([0,1,2,21,22,23])
    z=G[:,:576].reshape(len(x),24,24)[:,idx][:,:,idx]
    return np.column_stack((_flat(x),_flat(x[:,-2:])*2.,_flat(z),p))

@dataclass
class Model:
    surface: _Surface
    prior: _Sparse
    shift: float
    gain: float
    center: np.ndarray
    scale: np.ndarray
    design: np.ndarray
    weight: np.ndarray
    mode: int

    def zero(self,x):
        return self.prior.mean(_features(self.surface,_x(x)))

    def predict(self,x):
        x=_x(x)
        G=_features(self.surface,x)
        p=self.prior.mean(G)
        A=(_residual_features(G,x,p)-self.center)/self.scale
        dot=A@self.design.T/self.design.shape[1]
        if self.mode==1:dot=.5*(dot+dot**2)
        return self.shift+self.gain*p+dot@self.weight

def fit(demos,xs,ys,xt,yt):
    """Use (source_x, source_y, target_x, target_y) pairs as historical devices."""
    features=[];labels=[]
    for a,b,c,d in demos:
        f=_Surface.learn(a,b)
        features.append(_features(f,_x(c)))
        labels.append(_y(d,len(c)))
    if not features:raise ValueError('Historical pairs required')
    prior=_sparse(np.concatenate(features), np.concatenate(labels), 14)
    f=_Surface.learn(xs,ys)
    # Everything used by zero() is fixed before either xt or yt is read.
    x=_x(xt);y=_y(yt,len(x))
    G=_features(f,x)
    p=prior.mean(G)
    A=_residual_features(G,x,p)
    mu=A.mean(0);sd=A.std(0).clip(.2)
    Z=(A-mu)/sd
    K=Z@Z.T/Z.shape[1]
    # Penalized kernel adaptation anchored either to the observed response
    # or to the device prior. Choose by conditional target leave-one-out risk.
    n=len(x); I=np.eye(n)
    R=np.column_stack((y-p,y))
    winner=None;best=np.inf
    for mode,B in enumerate((K,.5*(K+K*K))):
        for reg in (.07,.38,1.8,12.,500.):
            V=np.linalg.inv(B+reg*I)
            b=V.sum(1);v=b/b.sum()
            offset=v@R
            w=V@R-b[:,None]*offset
            diag=np.maximum(1.e-10,np.diag(V)-v*b)
            losses=np.mean((w/diag[:,None])**2,0)
            j=int(losses.argmin())
            if losses[j]<best:
                best=losses[j]
                winner=Model(f,prior,float(offset[j]),float(1-j),mu,sd,Z,w[:,j],mode)
    return winner
