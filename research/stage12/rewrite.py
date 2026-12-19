"""A sparse interpreter over an unknown operator argument.
The compiler receives only calibration devices and their alternate readouts.
"""
import numpy as np
from functools import lru_cache
from dataclasses import dataclass,asdict
from lexicon import Primitive
from itertools import product

@lru_cache(None)
def vocab():
    # A port is the time index and input channel; both are inferred for each call.
    a=[('point',i,j) for i,j in product(range(24),repeat=2)]
    # Shift-equivariant reductions do not share a parameter with explicit taps.
    a += [('trace',i,j,p,q,k) for i,j in product(range(3),repeat=2)
           for p,q in product(range(3),repeat=2) for k in range(12)]
    return tuple(a)
def matrix(op,x):
    n=len(x);z=x.reshape(n,24)
    M=op(z[:,:,None],z[:,None,:])
    # All operands are evaluated under the frozen device response, never its simulator.
    W=np.arange(8,dtype=float)
    d=np.diff(x,axis=1,prepend=x[:,:1])
    h=np.concatenate((np.ones((n,8,1)),x,d,abs(x),np.broadcast_to(
        np.stack(((W-3.5)/4,.66**(7-W)),-1),(n,8,2))),2)
    blocks=[]
    for p,q in product(range(3),repeat=2):
        t=np.arange(max(p,q),8)
        v=M[:,(3*(t-p))[:,None,None]+np.arange(3)[None,:,None],(3*(t-q))[:,None,None]+np.arange(3)[None,None,:]]
        blocks.append(np.einsum('ntij,ntk->nijk',v,h[:,t]) /len(t))
    return np.concatenate((M.reshape(n,-1),np.stack(blocks,3).reshape(n,-1)),1)
def term(op,x,v):
    if v[0]=='point':
        r=x.reshape(len(x),24);return op(r[:,v[1]],r[:,v[2]])
    _,i,j,p,q,k=v;t=np.arange(max(p,q),8)
    u=op(x[:,t-p,i],x[:,t-q,j])
    if k==0:w=1.
    elif k<=3:w=x[:,t,k-1]
    elif k<=6:w=x[:,t,k-4]-x[:,np.maximum(0,t-1),k-4]
    elif k<=9:w=abs(x[:,t,k-7])
    elif k==10:w=(t-3.5)/4
    else:w=.66**(7-t)
    return np.mean(u*w,1)
def evaluate(op,x,key):
    if key[0]=='atom':return term(op,x,key[1])
    u=evaluate(op,x,key[1])
    if key[0]=='abs':return abs(u)
    if key[0]=='square':return u*u
    v=x.reshape(len(x),24)[:,key[2]]
    return v*u if key[0]=='mul' else abs(v)*u
def relink(t,rng):
    """Change bindings, keeping tree sizes and every operation fixed."""
    if t[0]=='atom':
        z=t[1]
        if z[0]=='point':return ('atom',('point',int((z[1]+rng.integers(1,24))%24),int((z[2]+rng.integers(1,24))%24)))
        return ('atom',('trace',int((z[1]+1)%3),int((z[2]+2)%3),*z[3:]))
    return (t[0],relink(t[1],rng),*t[2:])
@dataclass
class Rewrite:
    trees:list
    weights:list
    bias:float
    def run(self,op,x):
        return self.bias+np.stack([evaluate(op,x,t) for t in self.trees],1)@np.array(self.weights)
    def export(self):return asdict(self)
    def placebo(self):
        rng=np.random.default_rng(124663)
        return Rewrite([relink(t,rng) for t in self.trees],self.weights,self.bias)
    def calibrate(self,op,x,y):
        return Calibrated(self,op,*affine(self.run(op,x),y))
def affine(z,y):
    a=z-z.mean();w=float(a@y/(a@a+.025))
    return w,float(y.mean()-w*z.mean())
@dataclass
class Calibrated:
    rule:Rewrite
    op:Primitive
    gain:float=1.
    bias:float=0.
    def __call__(self,x):return self.bias+self.gain*self.rule.run(self.op,x)
def _fit(A,mu,scale,y):
    Z=(A-mu)/scale
    n=len(y);alpha=.014
    H=np.linalg.solve(Z.T@Z+np.eye(Z.shape[1])*n*alpha,Z.T)
    w=H@y
    return w/scale,float(y.mean()-mu@(w/scale)),(Z*H.T).sum(1)+1./n
def narrow(F,y):
    # Direct rebind: select one arbitrary call to the original operation and refit its scalar output.
    A=F[:,:576];W=A-A.mean(0)
    sd=np.linalg.norm(W,axis=0)
    j=int(np.argmax(abs(y@W)/np.maximum(1.e-8,sd)))
    g,b=affine(A[:,j],y)
    return Rewrite([('atom',vocab()[j])],[g],b)
def _new(Z,k,x,keys,F):
    u=Z[:,k];t=keys[k]
    # Dynamically grow the production with a new read port, or transform a generated node.
    F.extend([(u*u)[:,None],abs(u)[:,None],u[:,None]*x,u[:,None]*abs(x)])
    return [('square',t),('abs',t)]+[(op,t,j) for op in ('mul','amul') for j in range(x.shape[1])]
def compiler(F,x,y,history=True):
    """Forward residual pursuit. Every emitted operator accepts a future untrained symbol.
    Select length on disjoint demonstration devices. The cold analogue uses internal LOO.
    """
    n=288 if history else len(y)
    keys=[('atom',v) for v in vocab()]
    residual=y[:n]-y[:n].mean();use=[];best=None;score=np.inf
    X=x.reshape(len(x),24)
    values=F
    for step in range(10):
        block=values[:n];mu=block.mean(0);sd=block.std(0).clip(1.e-7)
        strength=abs(residual@(block-mu))/sd
        strength[576:len(vocab())]*=.99
        strength[len(vocab()):]*=.94
        if use:strength[use]=-1
        j=int(np.argmax(strength));use.append(j)
        w,b,hat=_fit(block[:,use],mu[use],sd[use],y[:n])
        error=y-(values[:,use]@w+b);residual=error[:n]
        if history:
            crit=float(np.mean(error[n:]**2)*(1+.012*step))
        else:
            crit=float(np.mean((error/np.maximum(.08,1-hat))**2)*(1+.155*step)+.02*step)
        if crit<score:
            best=use.copy();score=crit
        if step==9 or np.linalg.norm(residual)<1.e-9:break
        cols=[values];new=_new(values,j,X,keys,cols);keys+=new;values=np.concatenate(cols,1)
    raw=values[:,best]
    w,b,_=_fit(raw,raw.mean(0),raw.std(0).clip(1.e-7),y)
    return Rewrite([keys[k] for k in best],w.tolist(),b)
def teach(examples):
    """Exactly eight calibration objects. Last two choose length without seeing a new object."""
    if len(examples)!=8:raise ValueError('Need eight independent calibration devices')
    x=np.concatenate([a[1] for a in examples]);y=np.concatenate([a[2] for a in examples])
    F=np.concatenate([matrix(op,u) for op,u,_ in examples])
    assert len(x)==384 and F.shape==(384,len(vocab()))
    return compiler(F,x,y)
def describe(t):
    if t[0]=='atom':
        v=t[1]
        def port(i):return 'abc'[i%3]+'['+str(i//3+1)+']'
        if v[0]=='point':return 'F('+port(v[1])+','+port(v[2])+')'
        _,i,j,p,q,k=v
        lab=['1','a','b','c','da','db','dc','|a|','|b|','|c|','linear','decay'][k]
        return f"mean({lab} F({'abc'[i]}[t-{p}],{'abc'[j]}[t-{q}]))"
    return t[0]+'('+describe(t[1])+('' if len(t)==2 else ','+str(t[2]))+')'

