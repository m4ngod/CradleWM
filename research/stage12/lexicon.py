"""A persistent vocabulary of numerical operations. No task, rule or simulator import."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np

GRID=33
def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def calibrated(x):
    if np.ndim(x)!=3 or x.shape[1:]!=(8,3) or not np.isfinite(x).all() or abs(x).max()>1.000000001:
        raise ValueError('Expected histories in the calibrated input domain.')
    return x[:,-1,:2]
def controls(n=GRID):
    a=np.linspace(-1,1,n)
    return np.stack(np.meshgrid(a,a,indexing='ij'),-1).reshape(-1,2)
def grid_response(table,a,b):
    u=(a+1)*((GRID-1)*.5);v=(b+1)*((GRID-1)*.5)
    i=np.minimum(u.astype(np.int32),GRID-2);j=np.minimum(v.astype(np.int32),GRID-2)
    f=u-i;g=v-j
    return ((1-f)*((1-g)*table[i,j]+g*table[i,j+1])+f*((1-g)*table[i+1,j]+g*table[i+1,j+1]))
def pack(table,kind,meta):
    t=np.asarray(table).reshape(GRID,GRID)
    assert np.isfinite(t).all()
    return dict(version=1,kind=kind,body=t.tolist(),meta=meta)
class Primitive:
    def __init__(self,p):
        self.record=p;self.array=np.array(p['body'],float)
        if self.array.shape!=(GRID,GRID) or not np.isfinite(self.array).all():raise ValueError()
        self.array.flags.writeable=False
        self.id=fingerprint(p)
    def __call__(self,a,b):
        return grid_response(self.array,a,b)
    def apply(self,x):
        v=calibrated(x);return self(v[:,0],v[:,1])
    @property
    def interaction(self):
        t=self.array
        return float(np.sqrt(np.mean((t-t.mean(1,keepdims=True)-t.mean(0,keepdims=True)+t.mean())**2)))
class Language:
    """Content-addressed, append-only. One learned instruction has two available input ports."""
    def __init__(self,entries=()):
        self.entries={}
        for p in entries:self.add(Primitive(p))
    def add(self,op):
        if fingerprint(op.record)!=op.id:raise ValueError('changed before installation')
        self.entries.setdefault(op.id,json.dumps(op.record,allow_nan=False))
        return op.id
    def get(self,key):
        op=Primitive(json.loads(self.entries[key]))
        assert op.id==key
        return op
    def export(self):return [json.loads(p) for p in self.entries.values()]
    def check(self):
        for name in self.entries:self.get(name)
        return fingerprint(list(self.entries))
def kernel(X,Z,style,w):
    d=(X[:,None,:]-Z[None,:,:])**2
    a,b=np.exp(-.5*d/(w*w)).transpose(2,0,1)
    if style=='first':return a
    if style=='second':return b
    if style=='separate':return (a+b)*.5
    if style=='joint':return a*b
    if style=='mixed':return .62*a*b+.19*(a+b)
    raise ValueError(style)
def numerical(x,y):
    # Learn dependence on one dial, two separate dials, or a genuine two-argument response.
    n=len(y);noise=.245;power=max(.35,np.var(y)-noise)
    seen={}
    for style in ('first','second','separate','joint','mixed'):
        for width in (.22,.36,.52,.75,1.05,1.55):
            K=kernel(x,x,style,width)
            for frac in (.55,1.8):
                lam=frac*noise/power
                # Ordinary kriging with unknown constant. Conditional LOO residuals.
                M=np.linalg.inv(K+lam*np.eye(n))
                m=M.sum(1);mu=(m@y)/m.sum()
                alpha=M@(y-mu)
                diag=M.diagonal()-m*m/m.sum()
                loo=alpha/np.maximum(diag,1.e-8)
                loss=float(np.mean(loo**2))
                seen[style,width,frac]=loss,float(mu),alpha
    def best(styles):
        key=min((k for k in seen if k[0] in styles),key=lambda k:seen[k][0])
        loss,mu,alpha=seen[key];kind,width,frac=key
        table=mu+kernel(controls(),x,kind,width)@alpha
        # The only executable persists as a tabulated local response. No examples or fitting API needed.
        return Primitive(pack(table,kind,dict(width=width,regularization=frac,loo=loss)))
    return best(('first','second','separate','joint','mixed')),best(('first','second','separate'))
def legacy(x,y):
    """Stage 11 symbol vocabulary, using the known two-dial interface on constant sequences."""
    from baselines import invent
    def embed(q):return np.broadcast_to(np.column_stack((q,np.zeros(len(q))))[:,None,:],(len(q),8,3))
    model=invent.search(embed(x),y)
    return Primitive(pack(model.predict(embed(controls())),'graph11',dict(program=model.export())))
def qualify(x,y,rx):
    # No review observation until all forms and locations have been fixed.
    old=legacy(calibrated(x),y)
    proposed,additive=numerical(calibrated(x),y)
    a=old.apply(rx);b=proposed.apply(rx)
    used=False
    def judge(ry):
        nonlocal used
        if used:raise RuntimeError('one review')
        used=True
        if not np.isfinite(ry).all() or len(ry)!=16:raise ValueError()
        lo,ln=[float(np.mean(abs(v-ry))) for v in (a,b)]
        signal=float(np.mean(abs(ry)))
        # Refuse equivalence, a vanishing response or an instruction that helps only one observation.
        delta=abs(a-ry)-abs(b-ry)
        keep=bool(signal>.75 and ln<.9*lo and lo-ln>.05 and delta.sum()-delta.max()>0
                  and float(np.mean(abs(proposed.array-old.array)))>.05)
        valid=bool(signal>.75 and min(lo,ln)<.9*signal)
        if not valid:keep=False
        selected=proposed if keep else old
        return selected,old,additive,proposed,dict(installed=int(keep),valid=int(valid),
            validation_old=lo,validation_new=ln,type=proposed.record['kind'],novelty=proposed.interaction,
            op=selected.id)
    return judge

