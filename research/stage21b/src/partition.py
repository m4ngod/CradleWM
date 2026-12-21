"""Induce a sparse feedback equation from inferred transition partitions."""
from induce import *

def inputs(u,clear=False):
    fields=[np.ones_like(u[...,:1])*.50,u,np.abs(u),np.tanh(1.7*u)]
    for rate in (.35,.72,.92):
        f=filt(u,rate)
        fields.extend([.64*last(f),.43*np.abs(f),.6*last(filt(np.tanh(1.7*u),rate))])
    if clear:
        fields=[x if j<4 else 0*x for j,x in enumerate(fields)]
    return np.concatenate(fields,-1)
def decode(node,u,clear=False):
    w=np.asarray(node['coef'])
    score=inputs(u,clear)@w[:-1]
    z=np.zeros(len(u));h=np.empty_like(score)
    for t in range(score.shape[1]):
        h[:,t]=score[:,t]+w[-1]*z>0
        if not clear:z=h[:,t]
    return h

def classify(X,y):
    # Sparse logistic separation. Retain only supported terms of the decision equation.
    X=X.reshape(len(y),-1)
    take=np.arange(X.shape[1])
    for k in range(2):
        A=X[:,take]
        w=np.zeros(A.shape[1])
        for _ in range(12):
            p=1/(1+np.exp(-np.clip(A@w,-35,35)))
            penalty=.074 if k==0 else .018
            diag=penalty*np.eye(len(w))
            grad=A.T@(p-y)+penalty*w
            step=np.linalg.solve(A.T@((p*(1-p))[:,None]*A)+diag,grad)
            w-=step
            if abs(step).max()<1.e-5:break
        if k==0:
            importance=np.std(A,axis=0)*np.abs(w)
            take=np.unique([0,*np.argsort(-importance)[:7]])
    ans=np.zeros(X.shape[1]);ans[take]=w
    return ans

def split(r,u,y,nodes):
    # Infer hidden assignments from consistency of measured transitions under two regressions.
    v=y-r.mean(0);target=v.reshape(-1,5)
    x=np.concatenate([np.ones_like(v[...,:1]),last(v),u,np.tanh(1.6*u)],-1).reshape(len(target),-1)
    ds=execute(nodes,u)[0]
    old=target-x@reg(x,target,.15)
    _,_,rot=np.linalg.svd(old,full_matrices=False)
    proposals=[g.ravel()>.5 for g in ds]+[old@axis>0 for axis in rot[:2]]
    best=None
    for bit in proposals:
        for k in range(8):
            if min(bit.sum(),len(bit)-bit.sum())<5:break
            err=[]
            for mask in [~bit,bit]:
                W=reg(x[mask],target[mask],.13)
                err.append(((target-x@W)**2).mean(1))
            new=err[0]>err[1]
            score=np.minimum(*err).mean()
            if best is None or score<best[0]:best=(score,new)
            if np.array_equal(bit,new):break
            bit=new
    bit=(best[1] if best is not None else proposals[0]).reshape(len(y),8)
    # Fit both initial polarities and compare autonomous decoding on the fitting paths.
    choices=[]
    for b in [bit,~bit]:
        X=np.concatenate([inputs(u),last(b[...,None])],-1)
        w=classify(X,b.ravel().astype(float))
        node=dict(op='split',coef=w.tolist())
        choices.append((np.mean(decode(node,u)!=b),node))
    return [min(choices,key=lambda a:a[0])[1]]
