"""Fixed-architecture, final-label GRU baseline. Python + NumPy only."""
from dataclasses import dataclass
import operator
import numpy as np

WIDTH = 20
ALPHABET = 5

def _words(words):
    out = [tuple(map(operator.index,w)) for w in words]
    if any(a<0 or a>=ALPHABET for w in out for a in w):
        raise ValueError('Expected integer commands 0 to 4')
    return out

class _Packed:
    """Descending length packs only valid rows. No padding and no state leakage."""
    def __init__(self,words):
        lengths=np.fromiter(map(len,words),dtype=int,count=len(words))
        self.n=len(words)
        self.order=np.argsort(-lengths,kind='stable')
        runs=np.bincount(lengths)
        sizes=np.cumsum(runs[::-1])[::-1][1:]
        self.levels=[]
        a=[]
        for j,n in enumerate(sizes):
            self.levels.append((len(a),len(a)+int(n)))
            a.extend(words[i][j] for i in self.order[:n])
        self.ids=np.array(a,dtype=np.intp)
        self.hot=np.eye(ALPHABET,dtype=np.float32)[self.ids]

def _init(seed,h=WIDTH,kind=np.float32):
    rng=np.random.default_rng(int(seed))
    u=np.concatenate([np.linalg.qr(rng.normal(size=(h,h)))[0]*s for s in (1.,1.,1.48)],1)
    x=rng.normal(0,.65,(ALPHABET,3*h))
    x[:,:h]+=.6
    x[:,h:2*h]+=np.linspace(-2.25,1.,h)
    start=rng.normal(0,.12,h)
    v=rng.normal(size=h)/np.sqrt(h)
    return [a.astype(kind) for a in (u,x,start,v,np.zeros(1))]

def _run(plan,p,targets=None,features=False):
    """Normalized weighted half squared error, backpropagated through whole sequences."""
    u,x,start,v,bias=p
    h=len(v)
    state=np.broadcast_to(np.tanh(start),(plan.n,h)).copy()
    inputs=x[plan.ids]
    if targets is not None:
        before=np.empty((len(inputs),h),dtype=x.dtype)
        history=[]
    for lo,hi in plan.levels:
        s=state[:hi-lo]
        z=s@u
        gate=z[:,:2*h]
        gate+=inputs[lo:hi,:2*h]
        gate*=.5
        np.tanh(gate,out=gate)
        gate+=1.
        gate*=.5
        r,g=gate[:,:h],gate[:,h:]
        pre=z[:,2*h:]
        trial=np.tanh(pre*r+inputs[lo:hi,2*h:])
        if targets is not None:
            before[lo:hi]=s
            history.append((r,g,pre,trial))
        s+=g*(trial-s)
    if targets is None:
        raw=state if features else state@v+bias
        unsorted=np.empty_like(raw)
        unsorted[plan.order]=raw
        return unsorted
    y,w=targets
    err=state@v+bias-y[plan.order]
    d=err*w[plan.order]
    loss=.5*float(d@err)
    gv=state.T@d
    gb=d.sum(keepdims=True)
    ds=d[:,None]*v
    dx=np.empty_like(inputs)
    dc=np.empty_like(before)
    for (lo,hi),(r,g,pre,trial) in zip(plan.levels[::-1],history[::-1]):
        grad=ds[:hi-lo]
        diff=trial-before[lo:hi]
        da=grad*g*(1.-trial*trial)
        block=dx[lo:hi]
        block[:,:h]=(da*pre)*r*(1.-r)
        block[:,h:2*h]=(grad*diff)*g*(1.-g)
        dc[lo:hi]=da
        block[:,2*h:]=da*r
        grad*=1.-g
        grad+=block@u.T
    gu=before.T@dx
    dx[:,2*h:]=dc
    gx=plan.hot.T@dx
    gh=ds.sum(axis=0)*(1.-np.tanh(start)**2)
    return loss,[gu,gx,gh,gv,gb]

@dataclass
class Model:
    parameters:list
    location:float
    scale:float
    selected_step:int
    steps:int
    validation:float
    def predict(self,words):
        items=_words(words)
        return np.asarray(_run(_Packed(items),self.parameters),float)*self.scale+self.location

def _coalesce(words,y):
    y=np.asarray(y,dtype=float)
    items=_words(words)
    if not items or y.shape!=(len(items),) or not np.isfinite(y).all():
        raise ValueError('Need one finite scalar per command sequence')
    ids={}
    index=np.array([ids.setdefault(w,len(ids)) for w in items])
    counts=np.bincount(index)
    return list(ids),np.bincount(index,weights=y)/counts,counts

def fit(words,y,seed):
    items,values,counts=_coalesce(words,y)
    rng=np.random.default_rng(int(seed))
    order=rng.permutation(len(items))
    nval=max(1,len(items)//7) if len(items)>=12 else 0
    train=order[nval:]
    dev=order[:nval] if nval else train
    p=_init(seed)
    a=_Packed([items[i] for i in train])
    v=_Packed([items[i] for i in dev])
    center=float(values[train].mean())
    scale=max(float(values[train].std()),.05)
    z=(values-center)/scale
    weights=np.sqrt(counts[train])
    target=z[train].astype(np.float32),(weights/weights.sum()).astype(np.float32)
    first=[np.zeros_like(t) for t in p]
    second=[np.zeros_like(t) for t in p]
    best=float('inf')
    selected=0
    saved=[t.copy() for t in p]
    # A deterministic compute cap in processed command positions, not wall time.
    limit=max(115,min(360,1_750_000//max(len(a.ids),1)))
    for step in range(1,limit+1):
        loss,grad=_run(a,p,target)
        norm=np.sqrt(sum(float(np.sum(g*g)) for g in grad))
        if not np.isfinite(norm):raise FloatingPointError('Nonfinite gradient in GRU')
        clip=min(1.,1./(norm+1e-9))
        lr=.022*(1.-.8*step/limit)*np.sqrt(1.-.995**step)/(1.-.9**step)
        for pos,(t,g,m,b) in enumerate(zip(p,grad,first,second)):
            g*=clip
            m*=.9
            m+=.1*g
            b*=.995
            b+=.005*g*g
            t-=lr*m/(np.sqrt(b)+1e-8)
        if step==1 or step%5==0 or step==limit:
            score=float(np.mean(np.abs(_run(v,p)-z[dev])))
            if score<best-1e-5:
                selected=step
                saved=[t.copy() for t in p]
                best=score
            if step>=100 and step-selected>=75:break
    # Refit only the readout using all words, regularizing toward the validated head.
    h=_run(_Packed(items),saved,features=True).astype(float)
    design=np.column_stack((h,np.ones(len(h))))
    weight=np.sqrt(counts)
    head=np.r_[saved[3],saved[4]]
    q=design.T*weight
    delta=np.linalg.solve(q@design+np.eye(WIDTH+1)*.3,q@(z-design@head))
    head+=delta
    saved[3]=head[:-1].astype(np.float32)
    saved[4]=head[-1:].astype(np.float32)
    return Model(saved,center,scale,selected,step,best*scale)

