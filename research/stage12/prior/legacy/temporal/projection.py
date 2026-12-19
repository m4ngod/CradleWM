"""Fit a one-axis temporal projection and an unknown scalar readout from endpoints."""
from dataclasses import dataclass
import numpy as np

def unit(v):
    return v / np.maximum(1.e-9,np.linalg.norm(v,axis=-1,keepdims=True))

def anchors():
    t=np.arange(8)
    b=np.cos((t+.5)*np.pi/8*np.arange(8)[:,None])
    smooth=np.linalg.inv(np.eye(8)+3*np.diff(np.eye(8),n=2,axis=0).T@np.diff(np.eye(8),n=2,axis=0))
    # All anchors are fixed, including the pseudorandom ones.
    a=np.random.default_rng(64159).normal(size=(96,8))@smooth
    r=np.vstack([b,np.eye(8),np.tril(np.ones((8,8))),np.triu(np.ones((8,8))),a])
    return unit(r)
D=np.diff(np.eye(8),n=2,axis=0)
P=D.T@D

def feat(z,width):
    d=z[...,None]-np.linspace(-3.75,3.75,16)
    return np.exp(-.5*(d/width)**2),-d/width**2
@dataclass
class Sensor:
    axis:int
    time:np.ndarray
    width:float
    weights:np.ndarray
    offset:float
    def __call__(self,x):
        z=x[:,:,self.axis]@self.time*np.sqrt(3.)
        return self.offset+feat(z,self.width)[0]@self.weights

def fit(z,y,width):
    U,Q=feat(z,width)
    A=U-U.mean(1,keepdims=True)
    T=A.swapaxes(-1,-2)
    K=T@A+.004*np.eye(A.shape[-1])
    H=A@np.linalg.inv(K)
    W=H.swapaxes(-1,-2)@y
    e=(A@W[...,None])[...,0]-y+y.mean()
    cv=np.mean((e/np.maximum(1-1/len(y)-(H*A).sum(-1),.01))**2,1)
    b=y.mean()-(U.mean(1)*W).sum(1)
    return cv,W,b,e,H,T,((Q*U)@W[...,None])[...,0]

def learn(x,y):
    """Profile out linear response coefficients, then update all normalized time weights."""
    X=x.transpose(2,0,1)*np.sqrt(3.)
    init=anchors()
    axes=np.repeat(np.arange(3),len(init))
    w=np.tile(init,(3,1))
    V=X[axes]
    z=(V@w[...,None])[...,0]
    def choose(q,t,a,B,k,width):
        j=int(np.argmin(q))
        return float(q[j]),Sensor(int(a[j]),t[j].copy(),width,B[j].copy(),float(k[j]))
    fixed=[];learned=[]
    for width in (.72,1.08):
        cv,B,b,*_=fit(z,y,width)
        fixed.append(choose(cv,w,axes,B,b,width))
        candidates=[]
        for i in np.argsort(cv):
            if all(axes[j]!=axes[i] or abs(w[i]@w[j])<.98 for j in candidates):
                candidates.append(i)
            if len(candidates)==8:break
        q0=unit(np.linalg.solve(X.swapaxes(1,2)@X+.1*np.eye(8),
                                (X.swapaxes(1,2)@y)[...,None])[...,0])
        t=np.vstack([w[candidates],q0])
        a=np.r_[axes[candidates],np.arange(3)]
        # Two curvatures share the same initializations and identical observation sets.
        lam=np.repeat([36.,220.],len(t))
        t=np.tile(t,(2,1));a=np.tile(a,2)
        A=X[a]; I=np.eye(8)
        damping=np.full(len(a),3.)
        def evaluate(u):
            r=fit((A@u[...,None])[...,0],y,width)
            obj=(r[3]**2).sum(1)+.004*(r[1]**2).sum(1)+lam*((u@D.T)**2).sum(1)
            return obj,r
        loss,r=evaluate(t)
        for _ in range(20):
            cv,B,b,e,H,T,slope=r
            jac=A*slope[...,None]
            jac=jac-H@(T@jac)
            M=I-t[:,:,None]*t[:,None,:]
            JT=jac.swapaxes(-1,-2)
            lhs=M@(JT@jac+lam[:,None,None]*P)@M+(damping+.08)[:,None,None]*I
            rhs=(JT@e[...,None])[...,0]+lam[:,None]*(t@P)
            step=np.linalg.solve(lhs,M@rhs[...,None])[...,0]
            step/=np.maximum(1.,np.linalg.norm(step,axis=1,keepdims=True)/.30)
            alt=unit(t-step)
            new,r2=evaluate(alt)
            ok=new<loss
            damping=np.clip(damping*np.where(ok,.35,7.),.01,1.e5)
            t[ok]=alt[ok];loss[ok]=new[ok]
            for u,v in zip(r,r2):u[ok]=v[ok]
        cv,B,b=r[:3]
        learned.append(choose(cv,t,a,B,b,width))
    return dict(update=min(learned,key=lambda s:s[0])[1],fixed=min(fixed,key=lambda s:s[0])[1])
