"""Symbolic induction of a transition from noisy end-of-run readings only.
No predictors in this file access the simulator, teacher states, or intermediate labels.
"""
from itertools import product
from dataclasses import dataclass,asdict
import numpy as np

OPS=(np.add,np.subtract,lambda a,b:b-a,np.multiply,np.minimum,np.maximum)
NAMES=('add','subtract','reverse_subtract','multiply','minimum','maximum')
# Left-comb is sufficient for three leaves and reverse subtraction.
TERMS=np.array(list(product(range(3),repeat=3)))
SHIFTS=np.array(list(product(np.linspace(-.5,.5,5),repeat=3)))
K=32
NCOARSE=36*len(TERMS)*len(SHIFTS)

def apply(k,a,b):
    if np.isscalar(k):return OPS[k](a,b)
    out=np.empty_like(a)
    for i in np.unique(k):
        idx=(k==i)
        out[idx]=OPS[i](a[idx],b[idx])
    return out

def roll(X,terms,bias,p,q):
    # Input displacement is normalised to [-1,1]. A register in [-2,2]
    # keeps all generic candidate programs bounded on long sequences.
    z=np.zeros((len(terms),len(X)),dtype=X.dtype)
    planes=np.eye(3,dtype=X.dtype)[terms].transpose(1,2,0)[...,None]
    b=np.asarray(bias,dtype=X.dtype).T[:,:,None]
    for x in X.T:
        v=[m[0]*x+m[1]*z+c for m,c in zip(planes,b)]
        z=np.clip(apply(q,apply(p,v[0],v[1]),v[2]),-2,2)
    return z

def score(z,y):
    m=z.mean(1);mu=y.mean()
    h=z-m[:,None]
    den=(h*h).sum(1)
    gain=(h@(y-mu))/(den+1.e-7)
    intercept=mu-m*gain
    err=gain[:,None]*h-(y-mu)
    loss=(err*err).mean(1)
    return loss,gain,intercept

@dataclass
class Program:
    terms:list
    bias:list
    ops:list
    gain:float
    intercept:float
    def trace(self,series,reset=False):
        X=np.asarray(series,float)/4.
        z=np.zeros(len(X));hist=[]
        for x in X.T:
            if reset:z.fill(0.)
            args=[(x,z,0.)[t]+b for t,b in zip(self.terms,self.bias)]
            f=OPS[self.ops[0]](args[0],args[1])
            z=np.broadcast_to(np.clip(OPS[self.ops[1]](f,args[2]),-2,2),(len(X),)).copy()
            hist.append(z)
        return np.asarray(hist).T
    def predict(self,x,reset=False):return self.trace(x,reset)[:,-1]*self.gain+self.intercept
    def expression(self):
        terms=[f'({("x","state","0")[t]}{b:+.6g})' for t,b in zip(self.terms,self.bias)]
        return f'{NAMES[self.ops[1]]}({NAMES[self.ops[0]]}({terms[0]}, {terms[1]}), {terms[2]})'
    def export(self):return asdict(self)

def candidates(series,y):
    if series.shape!=(384,8) or y.shape!=(384,):raise ValueError('384 runs of 8 commands expected')
    X=series/4.
    g=np.repeat(TERMS,len(SHIFTS),axis=0)
    b=np.tile(SHIFTS,(len(TERMS),1))
    pool=[]
    for p,q in product(range(6),repeat=2):
        z=roll(X[:48].astype('f'),g,b,p,q)
        loss,_,_=score(z,y[:48].astype('f'))
        ids=loss.reshape(len(TERMS),-1).argmin(1)+np.arange(len(TERMS))*len(SHIFTS)
        pool.extend((float(loss[i]),p,q,g[i],b[i],z[i]) for i in ids)
    selected=[];seen=set()
    for loss,p,q,term,bias,z in sorted(pool,key=lambda t:t[0]):
        # Deduplicate devices producing the same prediction up to final scale and shift.
        if z.std()<1.e-5:continue
        v=(z-z.mean())/z.std()
        key=np.round(v*np.sign(v[np.argmax(abs(v))]),3).tobytes()
        if key in seen:continue
        seen.add(key);selected.append((p,q,term,bias))
        if len(selected)==K:break
    p,q,g,b=map(np.array,zip(*selected))
    # Refine each offset with the same step schedule for every expression.
    # Fit affine readout jointly by least squares. Use only actual rollouts.
    basis=np.vstack((np.zeros(3),np.eye(3),-np.eye(3)))
    for step in 2.**(-np.arange(3,11)):
        trials=(b[:,None,:]+step*basis).reshape(-1,3)
        z=roll(X,np.repeat(g,7,axis=0),trials,np.repeat(p,7),np.repeat(q,7))
        loss,_,_=score(z,y)
        b=trials[np.arange(len(g))*7+loss.reshape(-1,7).argmin(1)]
    # Prefer a shorter description when removing a leaf offset changes
    # training MSE by less than a one-parameter BIC penalty.
    for j in range(3):
        alt=b.copy();alt[:,j]=0.
        full=score(roll(X,g,b,p,q),y)[0]
        reduced=score(roll(X,g,alt,p,q),y)[0]
        b[reduced<=full*np.exp(np.log(len(X))/len(X)),j]=0.
    z=roll(X,g,b,p,q)
    loss,w,h=score(z,y)
    ans=[]
    for i in np.argsort(loss):
        candidate=Program(g[i].tolist(),b[i].tolist(),[int(p[i]),int(q[i])],float(w[i]),float(h[i]))
        ans.append(candidate)
    return ans

def spline(series,y):
    v=series[:,-1]/4.
    def one(n):
        knots=np.linspace(-1,1,n+1)
        A=np.maximum(1.-np.abs(v[:,None]-knots)*(n/2),0.)
        return dict(knots=knots.tolist(),ys=np.linalg.lstsq(A,y,rcond=None)[0].tolist())
    return [one(n) for n in (1,4,12,24)]

def instant(obj,X):
    return np.interp(X[:,-1]/4.,obj['knots'],obj['ys'])

def fit(train,y,dev,dy):
    if dev.shape!=(128,8) or dy.shape!=(128,):raise ValueError('128 independent reviews required')
    err=lambda p:float(np.mean(np.abs(p-dy)))
    plain=min(spline(train,y),key=lambda q:err(instant(q,dev)))
    programs=candidates(train,y)
    proposal=min(programs,key=lambda q:err(q.predict(dev)))
    old,proposed,without=err(instant(plain,dev)),err(proposal.predict(dev)),err(proposal.predict(dev,True))
    # Use a register only if it materially beats both a static curve and erasure.
    promote=proposed+.05<=min(old,without) and proposed<=.90*min(old,without)
    return dict(program=proposal.export(),expression=proposal.expression(),plain=plain,memory=bool(promote),
                heldout_mae=proposed,static_mae=old,erased_mae=without)

def predict(record,X):
    if record['memory']:return Program(**record['program']).predict(X)
    return instant(record['plain'],X)

