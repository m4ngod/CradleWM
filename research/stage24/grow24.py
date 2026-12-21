"""Stage 24 graph search. No environments, mechanism labels or previous agents.
Nodes take arbitrary signed affine combinations followed by a unary nonlinearity.
Indices select the nonlinearity. Only the last node has an outgoing delay.
"""
from dataclasses import dataclass
import numpy as np
import hashlib,json

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def phi(u):
    x,y=u[...,0],u[...,1]
    return np.stack((x*0+1,x,y,x*x,x*y,y*y,abs(x),abs(y)),axis=-1)
def lag(v,k):
    return np.pad(v,((0,0),(k,0),(0,0)))[:,:v.shape[1]]
def predefined(u,k):
    x=phi(u)
    if k==0:return x
    if k>0:return np.concatenate([x]+[lag(x[...,1:3],i) for i in range(1,k+1)],axis=-1)
    seq=[]
    for a in (.25,.65,.92):
        h=np.zeros_like(u)
        for t in range(len(u[0])):
            h[:,t]=u[:,t]+(a*h[:,t-1] if t else 0)
        seq.append(h)
    return np.concatenate([x]+seq,axis=-1)
def activation(a,mode):
    # Identity, positive part, tanh and absolute value. Overflow protection
    # at 50 is monitored separately and has no fitted threshold.
    z=np.tanh(a)
    b=np.where(mode==0,a,np.where(mode==1,np.maximum(a,0),np.where(mode==2,z,abs(a))))
    d=np.where(mode==0,1.,np.where(mode==1,a>0,np.where(mode==2,1-z*z,np.sign(a))))
    return np.clip(b,-50.,50.),d*(abs(b)<50.)

def unroll(w,k,u,grad=False,erase=False):
    # Batch candidate programs, entire paths and analytic sensitivities.
    b,p=w.shape;m,t,_=u.shape;h=len(k[0])
    z=np.zeros((b,m))
    dz=np.zeros((b,m,p)) if grad else None
    traces=[];ders=[]
    for i in range(t):
        if erase:z.fill(0)
        vals=[np.ones_like(z),np.broadcast_to(u[:,i,0],z.shape),np.broadcast_to(u[:,i,1],z.shape),z]
        if grad:jacs=[dz]
        offset=0
        for j in range(h):
            end=offset+4+j
            ww=w[:,offset:end]
            mat=np.stack(vals,axis=-1)
            val,dp=activation((mat@ww[:,:,None])[:,:,0],k[:,j:j+1])
            vals.append(val)
            if grad:
                dv=ww[:,3,None,None]*jacs[0]
                for r in range(j):dv+=ww[:,4+r,None,None]*jacs[r+1]
                dv[:,:,offset:end]+=mat
                jacs.append(dp[:,:,None]*dv)
            offset=end
        traces.append(np.stack(vals[3:],axis=-1))
        z=val
        if grad:
            ders.append(np.stack(jacs,axis=2))
            dz=jacs[-1]
    a=np.stack(traces,axis=2)
    if not grad:return a
    return a,np.stack(ders,axis=2)

def design(a,u,rich):
    b,m,t,h=a.shape
    x=np.broadcast_to(phi(u),(b,m,t,8))
    f=[x,a]
    if rich:
        z=a[...,-1:];prev=a[...,:1]
        f.extend([z*z,z*prev,z*u[None],prev*u[None]])
    return np.concatenate(f,axis=-1).reshape(b,m*t,-1)
def linear(x,y,ridge):
    h=x.swapaxes(-1,-2)
    a=h@x+ridge*np.eye(x.shape[-1])
    return np.linalg.solve(a,h@y)
def loss(pred,y):
    e=abs(pred-y)
    return float(.58*e.mean()+.42*e[:,-1].mean())

@dataclass
class Model:
    spec:dict
    coef:np.ndarray
    bound:np.ndarray
    clear:bool=False
    def states(self,u):
        w=np.array([self.spec['w']]);k=np.array([self.spec['nodes']])
        return unroll(w,k,u,erase=self.clear)
    def rollout(self,u):
        if 'nodes' in self.spec:
            x=design(self.states(u),u,self.spec['rich'])[0].reshape(*u.shape[:2],-1)
        else:x=predefined(u,self.spec['lags'])
        return np.clip(x@self.coef,-self.bound,self.bound)
def fit(spec,u,y,clear=False):
    if 'nodes' in spec:
        a=unroll(np.array([spec['w']]),np.array([spec['nodes']]),u,erase=clear)
        x=design(a,u,spec['rich'])[0]
        ridge=.035 if len(u)<6 else .012
    else:
        x=predefined(u,spec['lags']).reshape(len(u)*u.shape[1],-1)
        ridge=.16 if len(u)<6 else .035
    w=linear(x,y.reshape(-1,5),ridge)
    return Model(spec,w,np.maximum(1.,2.25*abs(y).max((0,1))),clear)
def solve(w,k,u,y,iters):
    # Variable projection eliminates readout weights before each graph edit.
    target=y.reshape(-1,5)
    b,p=w.shape
    lam=np.full(b,.035)
    best=np.full(b,np.inf)
    saved=w.copy()
    for i in range(iters+1):
        a,da=unroll(w,k,u,True)
        x=design(a,u,False)
        xt=x.transpose(0,2,1)
        M=xt@x+.016*np.eye(x.shape[-1])
        read=np.linalg.solve(M,xt@target)
        err=x@read-target
        obj=(err**2).sum((1,2))+.016*(read**2).sum((1,2))+.001*(w*w).sum(1)
        good=obj<best
        saved[good]=w[good];best[good]=obj[good]
        if i==iters:break
        # Differentiate the fitted graph and project out the fitted readout.
        raw=da.reshape(b,-1,a.shape[-1],p)
        jac=(raw.swapaxes(2,3)@read[:,None,8:]).reshape(b,-1,p*5)
        jac-=x@np.linalg.solve(M,xt@jac)
        jac=jac.reshape(b,-1,p,5).transpose(0,1,3,2).reshape(b,-1,p)
        jt=jac.transpose(0,2,1)
        h=jt@jac
        lam=np.clip(lam*np.where(good,.60,4.),1.e-5,100.)
        g=(jt@err.reshape(b,-1,1))[:,:,0]+.001*w
        diag=np.diagonal(h,axis1=1,axis2=2)+.1
        step=np.linalg.solve(h+(lam[:,None]*diag+.001)[:,:,None]*np.eye(p),g[:,:,None])[:,:,0]
        step/=np.maximum(1,np.linalg.norm(step,axis=1)/1.25)[:,None]
        # Rejected steps retract before taking a shorter step.
        if i:
            step[~good]=direction[~good]*.33
        direction=step.copy()
        w=np.clip(saved-step,-6.,6.)
    return saved,best

def construct(u,y,seed):
    """Grow the graph one node at a time. Parents compete with new starts."""
    rng=np.random.default_rng(seed)
    history=[]; answer=None;best=np.inf
    b=28
    for h in (1,2,3):
        p=4*h+h*(h-1)//2
        w=rng.normal(0,.64,(b,p))
        k=rng.integers(0,4,(b,h))
        if h>1:
            n=b//2
            take=np.arange(n)%len(oldw)
            w[:n,:oldw.shape[1]]=oldw[take]
            k[:n,:h-1]=oldk[take]
            w[:n,oldw.shape[1]:]*=.18
            w[:n,-1]+=1.
        w,err=solve(w,k,u,y,18 if h<3 else 14)
        ii=np.argsort(err)[:6];oldw=w[ii].copy();oldk=k[ii].copy()
        # Final structural selection uses a per-parameter charge.
        a=unroll(w,k,u)
        for rich in (False,True):
            x=design(a,u,rich)
            read=linear(x,y.reshape(-1,5),.035 if len(u)<6 else .012)
            rss=(((x@read)-y.reshape(-1,5))**2).sum((1,2))
            cost=rss+.010*(read**2).sum((1,2))+.003*(w*w).sum(1)
            cost+=.018*(5*(h+6*int(rich))+p)
            ids=np.argsort(cost)
            j=ids[0]
            history.append([h,rich,float(cost[j]),k[j].tolist()])
            if cost[j]<best:
                best=cost[j]
                answer=dict(nodes=k[j].tolist(),w=w[j].tolist(),rich=rich)
    return answer,history

def folds(u):
    for j in range(3):
        hold=np.arange(len(u))%3==j
        yield ~hold,hold
def cv(spec,u,y):
    pred=np.empty_like(y)
    for tr,te in folds(u):pred[te]=fit(spec,u[tr],y[tr]).rollout(u[te])
    return loss(pred,y),pred
def old(u,y):
    menu=[dict(lags=i) for i in (0,1,2,4,7,-1)]
    quality=[cv(spec,u,y) for spec in menu]
    winner=int(np.argmin([v[0] for v in quality]))
    e=abs(quality[winner][1]-y).mean((1,2))
    tolerance=max(.075,.20*float(np.mean(np.var(y,axis=(0,1)))**.5))
    return menu,quality[winner][0],winner,int((e>tolerance).sum()),e.tolist(),tolerance

def prepare(u,y,seed):
    menu,score,i,fail,e,tol=old(u,y)
    a=fit(menu[i],u,y)
    spec,hist=construct(u,y,seed) if fail>=2 else (None,[])
    b=fit(spec,u,y) if spec else a
    log=dict(score=score,prior=i,prior_spec=menu[i],fail=fail,e=e,tol=tol,challenger=spec,history=hist)
    return a,b,menu,log

def select(a,b,pool,u):
    x,y=(m.rollout(pool.reshape(-1,8,2)).reshape(-1,2,8,5) for m in (a,b))
    d=(x[:,0,-3:]-x[:,1,-3:])-(y[:,0,-3:]-y[:,1,-3:])
    disagreement=np.mean(abs(x-y),(1,2,3))
    score=(np.mean(abs(d),(1,2))+.45*disagreement)/(.35+np.mean(abs(x)+abs(y),(1,2,3)))
    dist=np.mean((pool[:,:,:,None,:]-u.transpose(1,0,2)[None,None])**2,axis=(2,4))
    coverage=dist.min(2).mean(1)+.4*np.mean((pool[:,0]-pool[:,1])**2,(1,2))
    return dict(active=int(score.argmax()),random=0,cover=int(coverage.argmax()))

def validate(a,b,x,y):
    # Hold both predictors fixed until the two query outcomes are compared.
    p,q=a.rollout(x),b.rollout(x)
    def contrast(u):return u[0,-3:]-u[1,-3:]
    d=contrast(q)-contrast(p)
    z=float((d*(contrast(y)-.5*(contrast(p)+contrast(q)))).sum()/max(1.e-10,.06*np.sqrt(2.*(d*d).sum())))
    gain=loss(p,y)-loss(q,y)
    return dict(z=z,gain=gain,write=bool(z>1.645 and gain>.02))
def shortlist(u,y,seed):
    menu,s,i,n,err,tol=old(u,y)
    options=[(s,menu[i])]
    if n>=2:
        pred=np.empty_like(y)
        for j,(tr,te) in enumerate(folds(u)):
            spec,_=construct(u[tr],y[tr],seed+10+j)
            pred[te]=fit(spec,u[tr],y[tr]).rollout(u[te])
        spec,_=construct(u,y,seed)
        options.append((loss(pred,y)+.01,spec))
    return min(options,key=lambda v:v[0]),options
def restore(u,y,local,record):
    s,spec=local
    if record is None:return fit(spec,u,y),False,None
    borrowed=cv(record,u,y)[0]+.004
    return (fit(record,u,y),True,borrowed) if borrowed<s else (fit(spec,u,y),False,borrowed)
