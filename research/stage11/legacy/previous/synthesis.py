"""Grow temporal expressions only from the current measurements. No simulator imports."""
from dataclasses import dataclass
import numpy as np
SD=.35*np.sqrt(2)
U=('abs','sq','tanh','delta','lag','acc','smooth','first','last','avg','max','min')
B=('mul','add','sub')
roots=('x0','x1','x2')
def unary(op,A):
    if op=='abs': return abs(A)
    if op=='sq': return A*A
    if op=='tanh':return np.tanh(A)
    if op=='delta': return np.diff(A,axis=-1,prepend=A[...,:1])
    if op=='lag': return np.concatenate([A[...,:1],A[...,:-1]],axis=-1)
    if op=='acc':return A.cumsum(-1)
    if op=='smooth':
        z=A.copy()
        for i in range(1,8):z[...,i]+=.72*z[...,i-1]
        return z
    if op=='first':return np.broadcast_to(A[...,:1],A.shape)
    if op=='last':return np.broadcast_to(A[...,-1:],A.shape)
    if op=='avg':return np.broadcast_to(A.mean(-1,keepdims=True),A.shape)
    if op=='max':return np.broadcast_to(A.max(-1,keepdims=True),A.shape)
    if op=='min':return np.broadcast_to(A.min(-1,keepdims=True),A.shape)
    raise ValueError(op)
def binary(op,a,b):
    if op=='mul':return a*b
    if op=='add':return a+b
    if op=='sub':return a-b
    raise ValueError(op)
def bound(z):return np.clip(z,-1.e4,1.e4)
def pool(A):
    return np.stack([A.mean(-1),A[...,-1],A.max(-1),A.min(-1),A[...,0],A.std(-1)],1)
def evaluate(t,x,memo):
    if t not in memo:
        if isinstance(t,str): a=x[:,:,int(t[1])]
        elif t[0]=='read':
            a=pool(evaluate(t[2],x,memo)[None])[0,t[1]]
        elif t[0]=='axis':a=x@np.asarray(t[1:])
        elif len(t)==2:a=unary(t[0],evaluate(t[1],x,memo))
        else:a=binary(t[0],evaluate(t[1],x,memo),evaluate(t[2],x,memo))
        memo[t]=bound(a)
    return memo[t]
def formula(t):
    if isinstance(t,str):return t
    if t[0]=='read':return ('mean','end','peak','trough','start','sd')[t[1]]+'('+formula(t[2])+')'
    if t[0]=='axis':return 'proj('+','.join('%.4g'%q for q in t[1:])+')'
    return t[0]+'('+','.join(formula(f) for f in t[1:])+')'
def length(t):
    if isinstance(t,str):return 1
    if t[0]=='read':return 1+length(t[2])
    if t[0]=='axis':return 2
    return 1+sum(length(f) for f in t[1:])
def unit(F):
    A=F-F.mean(axis=-1,keepdims=True)
    return A/np.maximum(np.sqrt(np.sum(A*A,axis=-1,keepdims=True)),1.e-8)
def strongest(scores,vectors,k,cut=.9999):
    # Screen exact/near copies of a program by predictions on the support alone.
    idx=np.argsort(-scores,kind='stable')[:max(k*10,100)]
    chosen=[]
    if len(idx)==0:return chosen
    mat=np.empty((k,vectors.shape[1]))
    for i in idx:
        if len(chosen) and np.any(abs(mat[:len(chosen)]@vectors[i])>cut):continue
        mat[len(chosen)]=vectors[i];chosen.append(int(i))
        if len(chosen)==k:break
    return chosen

@dataclass
class Dictionary:
    trees:list
    values:np.ndarray
    sizes:list
    counts:list
    def run(self,X):
        memo={}
        return np.column_stack([evaluate(t,X,memo) for t in self.trees])

def grow(x,y,residual,q,guide='real',depth=4):
    """Compile a new candidate dictionary. Only parent selection sees the search guide.
    Final scoring sees true targets even for the permuted-guide control."""
    seq=[*roots,('axis',*map(float,q))]
    A=np.stack([x[:,:,i] for i in range(3)]+[x@q])
    start=list(seq);starts=A.copy()
    rng=np.random.default_rng(90143)
    ix=rng.permutation(len(y)) if guide=='shuffle' else np.arange(len(y))
    bank=[];values=[];lens=[];counts=[]
    yy=y-y.mean();res=yy.copy()
    for level in range(depth+1):
        if level:
            # Each parent receives the same arithmetic and temporal edit opportunities.
            old=seq;X=A
            blocks=[unary(op,X) for op in U]
            seq=[(op,t) for op in U for t in old]
            for op in B:
                joined=binary(op,X[:,None],starts[None]).reshape(-1,len(y),8)
                blocks.append(joined)
                seq.extend((op,t,g) for t in old for g in start)
            A=bound(np.concatenate(blocks))
        counts.append(len(seq))
        F=pool(A).reshape(-1,len(y))
        Z=unit(F)
        dims=np.array([length(t) for t in seq])
        strength=np.abs(Z@unit(np.stack([yy,res,residual,abs(yy),abs(res)]))[:,ix].T)
        weight=1./(1+.009*dims)
        # Store high-scoring programs for subsequent head fitting on genuine data.
        score=(abs(Z@unit(yy))+ .25*abs(Z@unit(res)))*np.repeat(weight,6)
        high=strongest(score,Z,70)
        for j in high:
            bank.append(('read',j%6,seq[j//6]))
            values.append(F[j])
            lens.append(int(dims[j//6])+1)
        if level:
            V=unit(np.asarray(values))
            res=yy.copy()
            for step in range(2):
                z=V[np.argmax(abs(V@res))]
                res=res-z*(z@res)
        if level==0:continue
        if level==1:
            # Common one-edit anchors; including pool reductions allows products of summaries.
            start=start+seq
            starts=np.concatenate([starts,A])
        if level<depth:
            # Half the beam tests high direct association, the rest explores residuals
            # and sign-symmetric factors (large magnitude with small signed covariance).
            s=strength.reshape(len(seq),6,5)
            direct=s[:,:,0].max(1)
            if guide=='none':
                residual_score=direct
            else:
                residual_score=np.max(s[:,:,1:]*np.array([1.,1.,.92,.91]),axis=(1,2))
            V=unit(A.reshape(len(A),-1))
            first=strongest(weight*direct,V,12,.997)
            score=weight*residual_score
            if guide=='none':score=weight*direct
            score[first]=-1
            more=strongest(score,V,12,.997)
            take=list(dict.fromkeys(first+more))
            if len(take)<24:take.extend(i for i in np.argsort(-weight*direct)[:48] if i not in take)
            take=take[:24]
            A=A[take];seq=[seq[i] for i in take]
    return Dictionary(bank,np.asarray(values).T,lens,counts)

@dataclass
class Fit:
    trees:list
    coefs:np.ndarray
    mean:np.ndarray
    scale:np.ndarray
    bias:float
    knots:object=None
    def __call__(self,X):
        memo={}
        V=np.column_stack([evaluate(t,X,memo) for t in self.trees])
        z=(V-self.mean)/self.scale
        if self.knots is not None:z=np.column_stack([z,np.maximum(0.,z-self.knots)])
        return self.bias+z@self.coefs
    def export(self):
        return dict(trees=self.trees,coefs=self.coefs.tolist(),mean=self.mean.tolist(),scale=self.scale.tolist(),
                    bias=float(self.bias),knots=None if self.knots is None else self.knots.tolist())

def fit_head(F,trees,y,sizes,allow_spline=True):
    """Penalized leave-one-out error selects a sparse readout or a learned response curve."""
    mu=F.mean(0);sd=np.maximum(F.std(0),1.e-7);Z=(F-mu)/sd
    scale=SD**2+.035*np.var(y)
    scores=[];models=[]
    def attempt(ids,knots=None):
        ids=list(ids);V=Z[:,ids]
        if knots is not None:V=np.column_stack([V,np.maximum(0.,V-knots)])
        V=np.c_[np.ones(len(y)),V]
        ridge=.055 if knots is None else .45
        H=V@np.linalg.inv(V.T@V+np.diag([1.e-7]+[ridge]*(V.shape[1]-1)))
        w=y@H
        err=np.mean(((y-V@w)/np.maximum(1.-np.sum(H*V,1),.015))**2)
        score=err+scale*(.014*sum(sizes[i] for i in ids)+.33*(len(ids)-1)+(.15 if knots is not None else 0.))
        scores.append(score)
        models.append(Fit([trees[i] for i in ids],w[1:],mu[ids],sd[ids],w[0],knots))
        return y-V@w
    corr=abs(Z.T@y)/(1+.01*np.array(sizes))
    for i in strongest(corr,unit(F.T),12,.9997):
        e=attempt([i])
        if allow_spline:attempt([i],np.array([-1.2,-.4,.4,1.2]))
        j=int(np.argmax(abs(Z.T@e)/(1+.01*np.array(sizes))))
        if j!=i:attempt([i,j])
    return models[np.argmin(scores)]
def head(bank,y):
    return fit_head(bank.values,bank.trees,y,bank.sizes)
def refit(trees,x,y):
    memo={}
    F=np.column_stack([evaluate(t,x,memo) for t in trees])
    return fit_head(F,trees,y,[length(t) for t in trees])

@dataclass
class LearnedPool:
    """A learned temporal reduction, fitted on a generated stream."""
    tree:tuple
    weights:np.ndarray
    bias:float
    def __call__(self,X):
        return evaluate(self.tree,X,{})@self.weights+self.bias
    def export(self):
        return dict(stream=self.tree,weights=self.weights.tolist(),bias=float(self.bias))

def temporal(bank,x,y):
    # Induce a new linear temporal operator on the most promising nonlinear streams.
    Z=unit(bank.values.T)
    ix=strongest(abs(Z@y)/(1+.012*np.array(bank.sizes)),Z,32,.995)
    streams=list(dict.fromkeys([bank.trees[k][2] for k in ix]+list(roots)))
    memo={}
    F=np.stack([evaluate(t,x,memo) for t in streams])
    scale=np.maximum(F.std((1,2),keepdims=True),.001)
    V=F/scale
    V=np.concatenate([V,np.ones((len(V),len(y),1))],axis=2)
    W=V@np.linalg.inv(V.transpose(0,2,1)@V+.30*np.eye(V.shape[-1]))
    w=(W.transpose(0,2,1)@y)
    e=(V@w[:,:,None])[:,:,0]-y
    cv=np.mean((e/np.maximum(.02,1.-(W*V).sum(2)))**2,axis=1)
    k=np.argmin(cv*(1+.018*np.array([length(t) for t in streams])))
    out=LearnedPool(streams[k],w[k,:-1]/scale[k,0,0],w[k,-1])
    return out,float(cv[k])

def discover(x,y,residual,q,guide='real',depth=4):
    bank=grow(x,y,residual,q,guide,depth)
    expr=head(bank,y)
    temporal_fit,cv=temporal(bank,x,y)
    # A costly extra degree of freedom needs a margin over the simpler formula.
    if cv < .84*np.mean((expr(x)-y)**2):return temporal_fit,bank
    return expr,bank

