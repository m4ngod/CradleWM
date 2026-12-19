"""Induce executable stream-to-stream rewrite rules without a task identifier.
Every tree variable denotes an eight-element stream. No evaluation code is imported.
"""
from dataclasses import dataclass
import numpy as np
from functools import lru_cache
from itertools import permutations
U=('lag','diff','sum','sq','abs','tanh','center','start','end','max','min','reverse','mean','d2')
B=('mul','add','sub','max2','min2')
READ=('avg','end','start','sd','max','min','trend','span')
def one(k,x):
    if k=='lag': return np.concatenate((x[...,:1],x[...,:-1]),-1)
    if k=='diff':return x-one('lag',x)
    if k=='d2':return one('diff',one('diff',x))
    if k=='sum':return x.cumsum(-1)
    if k=='sq':return x*x
    if k=='abs':return abs(x)
    if k=='tanh':return np.tanh(x)
    if k=='center':return x-x.mean(-1,keepdims=True)
    if k=='reverse':return x[...,::-1]
    return np.broadcast_to(dict(start=lambda:x[...,:1],end=lambda:x[...,-1:],
                 max=lambda:x.max(-1,keepdims=True),min=lambda:x.min(-1,keepdims=True),
                 mean=lambda:x.mean(-1,keepdims=True))[k](),x.shape)
def two(k,a,b):
    return dict(mul=np.multiply,add=np.add,sub=np.subtract,max2=np.maximum,min2=np.minimum)[k](a,b)
def safe(v):return np.clip(v,-100,100)
def heads(x):
    return np.stack((x.mean(-1),x[...,-1],x[...,0],x.std(-1),x.max(-1),x.min(-1),
                     x@np.linspace(-.5,.5,8),x[...,-1]-x[...,0]),1)
def compute(t,x,memo):
    if t not in memo:
        if isinstance(t,int):v=x[:,:,t]
        elif len(t)==2:v=safe(one(t[0],compute(t[1],x,memo)))
        else:v=safe(two(t[0],compute(t[1],x,memo),compute(t[2],x,memo)))
        memo[t]=v
    return memo[t]
def rebind(t,p):
    if isinstance(t,int):return int(p[t])
    return (t[0],*(rebind(c,p) for c in t[1:]))
def show(t):
    if isinstance(t,int):return 'abc'[t]
    return t[0]+'('+','.join(show(q) for q in t[1:])+')'
def size(t):
    return 0 if isinstance(t,int) else 1+sum(size(c) for c in t[1:])
def signature(t):
    # Conservative syntactic witness. Both parents must perform work, and
    # at least one must access another time. Excludes bare leaves, exact copies.
    if isinstance(t,int):return False
    if len(t)==3 and all(not isinstance(r,int) for r in t[1:]) and t[1]!=t[2]:
        if any(op+'(' in show(t) for op in ('lag','diff','d2','sum','reverse','center')):
            return True
    return any(signature(c) for c in t[1:])
def load_tree(t):return t if isinstance(t,int) else (t[0],*(load_tree(c) for c in t[1:]))
def unit(v):
    v=v-v.mean(-1,keepdims=True)
    return v/np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True))
@dataclass
class Rule:
    # Each stream is a callable macro R(a,b,c). Readouts and fitted weights are separate.
    body:list
    heads:list
    beta:list
    bias:float
    path:list
    def predict(self,x):
        cache={}
        v=np.stack([compute(t,x,cache) for t in self.body])
        H=heads(v)
        return self.bias+np.asarray(self.beta)@H[np.arange(len(self.body)),self.heads]
    def export(self):
        return dict(body=self.body,heads=self.heads,beta=self.beta,bias=self.bias,path=self.path,
                    programs=[READ[h]+'('+show(t)+')' for t,h in zip(self.body,self.heads)],
                    fork=any(signature(t) for t in self.body))
    @classmethod
    def load(cls,d):return cls([load_tree(t) for t in d['body']],d['heads'],d['beta'],d['bias'],d['path'])

def unique(scores,L,k):
    # Keep structurally diverse parents. Several readouts may refer to one rule.
    order=np.argsort(-scores,kind='stable')[:max(k*10,80)]
    chosen=[];vec=np.empty((k,L.shape[-1]))
    for i in order:
        if scores[i]<=1.e-10:break
        if len(chosen) and np.max(abs(vec[:len(chosen)]@L[i]))>.99999:continue
        vec[len(chosen)]=L[i];chosen.append(int(i))
        if len(chosen)>=k:break
    return chosen or [0]
def select(trees,F,y,counts):
    # Greedy sparse linear readout. Conditional score penalizes each new term.
    n=len(y);Y=y-y.mean()
    mean=F.mean(1);sd=F.std(1).clip(1.e-6)
    Z=(F-mean[:,None])/sd[:,None]
    cost=np.array([size(t) for t,h in trees])
    residual=Y;chosen=[];best=np.inf;answer=None
    for i in range(5):
        score=abs(Z@residual)/(1+.014*cost)
        if chosen:score[np.max(abs(Z@Z[chosen].T),axis=1)>.97*n]=-1
        j=int(score.argmax())
        if score[j]<1.e-7 and i:break
        chosen.append(j)
        A=Z[chosen];H=np.linalg.solve(A@A.T+.025*n*np.eye(i+1),A)
        w=H@Y
        residual=Y-w@A
        loss=np.mean((residual/np.maximum(.1,1.-1/n-(A*H).sum(0)))**2)
        crit=loss*(1+.125*i)+.017*i
        if crit<best:
            best=crit
            coeff=w/sd[chosen]
            answer=Rule([trees[j][0] for j in chosen],[trees[j][1] for j in chosen],
                        coeff.tolist(),float(y.mean()-coeff@mean[chosen]),list(counts))
    return answer
def search(x,y,serial=False,random_guide=False):
    """A changing graph frontier. A generated node may supply either or both parents.
    No production lists a proposed full edit. Candidate bodies have data-dependent depth.
    """
    n=len(y);base=x.transpose(2,0,1);leaves=[0,1,2]
    trees=list(leaves);seq=base
    outputs=[];features=[];trace=[]
    rng=np.random.default_rng(810234)
    guide=rng.permutation(y) if random_guide else y
    yy=unit(guide)
    target=unit(y)
    residual=yy.copy()
    for depth in range(4):
        if depth:
            # Generate missing wiring. Keep atomic streams available at every step.
            s=trees;V=seq
            if depth==2: # retain every primitive applied to a bare stream
                s=prev_names;V=prev_values
            r=leaves if serial else s
            W=base if serial else V
            left,right=np.indices((len(s),len(r))).reshape(2,-1)
            proposals=[(op,t) for op in U for t in s]
            arrays=[one(op,V) for op in U]
            for op in B:
                keep=np.ones(len(left),dtype=bool) if serial or op=='sub' else (left<right)
                a,b=left[keep],right[keep]
                proposals.extend((op,s[i],r[j]) for i,j in zip(a,b))
                arrays.append(two(op,V[a],W[b]))
            trees,seq=proposals,safe(np.concatenate(arrays))
        if depth==1:
            prev_names=leaves+trees[:len(U)*3]
            prev_values=np.concatenate((base,seq[:len(U)*3]))
        trace.append(len(trees))
        Q=heads(seq).reshape(-1,n)
        A=unit(Q)
        cost=np.repeat(np.array([size(t) for t in trees]),len(READ))
        relevance=(abs(A@target)+.10*abs(A@unit(abs(y))))/(1+.015*cost)
        # Diverse readout shortlist for data-dependent residual fitting.
        idx=np.argsort(-relevance,kind='stable')[:min(len(A),240)]
        outputs.extend((trees[i//len(READ)],int(i%len(READ))) for i in idx)
        features.append(Q[idx].copy())
        if depth<3:
            strength=(abs(A@yy)+.35*abs(A@residual)+.12*abs(A@unit(abs(guide))))/(1+.015*cost)
            if random_guide:strength=rng.random(len(A))/(1+.015*cost)
            chosen=unique(strength,A,22)
            jj=list(dict.fromkeys(i//len(READ) for i in chosen))
            trees=leaves+[trees[i] for i in jj]
            seq=np.concatenate((base,seq[jj]),0)
            residual=yy.copy()
            for i in chosen[:2]:residual-=A[i]*(residual@A[i])
    return select(outputs,np.concatenate(features),y,trace)
def transfer(x,y,source,permute=True):
    """A frozen edit may be called at any channel substitution, never rewritten."""
    terms=list(dict.fromkeys(rebind(t,p) for t in source.body for p in
               (permutations(range(3)) if permute else [(0,1,2)])))
    memo={};V=np.stack([compute(t,x,memo) for t in terms])
    F=heads(V).reshape(-1,len(y))
    return select([(t,h) for t in terms for h in range(len(READ))],F,y,[len(terms)])
def perturb(t):
    # Same tree, depths, operator labels and arity. Only the terminal port changes.
    if isinstance(t,int):return (t+1)%3
    return (*t[:-1],perturb(t[-1]))
def fixed_structure(x,y,source):
    # Preserve head choices as well, refit intercept and linear coefficients.
    roots=[perturb(t) for t in source.body]
    memo={}
    F=heads(np.stack([compute(t,x,memo) for t in roots]))[np.arange(len(roots)),source.heads]
    sd=F.std(1).clip(1.e-6)
    Z=(F-F.mean(1,keepdims=True))/sd[:,None]
    w=np.linalg.solve(Z@Z.T+.025*len(y)*np.eye(len(roots)),Z@(y-y.mean()))/sd
    return Rule(roots,source.heads,w.tolist(),float(y.mean()-w@F.mean(1)),source.path)
def macro(model):
    # Compile only generated multi-parent edits. Drop the original scalar readout.
    # The returned program exports its argument slots and can be linked into new callers.
    keep=[t for t in model.body if signature(t)]
    if not keep:return None
    return Rule(keep,[],[],0.,[]).export()
def install(x,y,lib):
    """Generate a new context around an immutable source instruction.

    Each new symbol may be used with re-bound channels and be consumed by a
    new outer node. An old expression's scalar output is never copied.
    """
    src=Rule.load(lib)
    memo={}
    calls=list(dict.fromkeys(rebind(t,p) for t in src.body for p in permutations(range(3))))
    parents=[(op,t) for t in calls for op in U]
    parents.extend((op,t,j) for op in B for t in calls for j in range(3))
    allterms=calls+parents
    V=np.stack([compute(t,x,memo) for t in allterms])
    return select([(t,h) for t in allterms for h in range(len(READ))],
                  heads(V).reshape(-1,len(y)),y,[len(calls),len(parents)])
def error(f,x,y):return float(np.mean((f(x)-y)**2)**.5)
def train(x,y,previous):
    # Detect failure of even the selected stage-ten finalist on held-out fitting data.
    report=previous.info
    rmse=report['prefix_rmse'][report['full']]
    need=bool(rmse>report['threshold'])
    partial=search(x[:36],y[:36]);rule=search(x,y)
    loss=error(partial.predict,x[36:],y[36:])
    choose=need and loss<.98*rmse
    return rule,dict(alarm=need,rmse=rmse,threshold=report['threshold'],
                     forecast_error=loss,propose=choose)
def adapt(x,y,base_loss,source):
    if source is None:return None,False,None
    prefix=transfer(x[:36],y[:36],source)
    e=error(prefix.predict,x[36:],y[36:])
    return transfer(x,y,source),bool(e<.98*base_loss),e

