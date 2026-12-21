"""Executable records for Stage 25. The learner has no simulator imports."""
from dataclasses import dataclass
import numpy as np
from frozen import grow24 as g

def _actions(u):
    x,y=u.transpose(2,0,1)
    v=np.stack([x,y,(x+y)*.70710678,(x-y)*.70710678])
    return np.concatenate([np.maximum(v,0),np.maximum(-v,0),abs(v),v*v]),v

def basis(u,bank,pars,clear=False):
    # g,h index two learned action transforms. Accumulate, clip and release.
    lib,axes=_actions(u)
    i,j=bank.T
    a,b,d,z0,power_in,power_out=pars.T[:,:,None]
    plus=lib[i]*a[:,:,None]
    minus=lib[j]*b[:,:,None]
    z=z0
    buf=[]
    for t in range(u.shape[1]):
        before=d*(z0 if clear else z)
        mid=np.minimum(1.,before+plus[:,:,t]*(1-before)**power_in)
        z=np.maximum(0.,mid-minus[:,:,t]*mid**power_out)
        buf.append(np.stack(np.broadcast_arrays(before,mid,z),-1))
    state=np.stack(buf,2)
    l,m,r=state.transpose(3,0,1,2)
    v,w=axes[i%4],axes[j%4]
    up=m-l
    down=m-r
    dyn=np.stack((r,up,down,up*(m+l),down*(m+r),np.sqrt(m)-np.sqrt(l),
                  np.sqrt(m)-np.sqrt(r),up*np.sign(v),down*np.sign(w),
                  up*abs(v),down*abs(w),up*up,down*down,r*u[None,:,:,0],r*u[None,:,:,1]),-1)
    x=np.concatenate([np.broadcast_to(g.phi(u),(*r.shape,8)),dyn],-1)
    return x,r

def design(spec,u,clear=False):
    x,r=basis(u,np.array([spec['ops']]),np.array([spec['params']]),clear)
    return x[0][...,spec['features']],r[0]

def search(u,y,seed):
    rnd=np.random.default_rng(seed)
    # Dense axial coverage, plus mixed directions. Refine different operator pairs.
    axis=np.arange(16).reshape(4,4)[:,:2].ravel()
    ij=np.array(np.meshgrid(axis,axis)).reshape(2,-1).T
    bank=np.concatenate([np.repeat(ij,12,axis=0),rnd.integers(16,size=(192,2))])
    n=len(bank)
    params=np.column_stack((np.exp(rnd.uniform(-1.95,.4,(n,2))),
            np.minimum(1,rnd.uniform(.70,1.22,n)),np.clip(rnd.uniform(-.35,1.35,n),0,1),
            rnd.choice([0.,.5,1.],size=(n,2),p=[.75,.125,.125])))
    params[np.arange(n)%3!=2,4:]=0.
    response=y.reshape(-1,5)
    def objective(bank,pars):
        x=basis(u,bank,pars)[0].reshape(len(bank),len(response),-1)
        w=g.linear(x,response,.012)
        return ((x@w-response)**2).sum((1,2))+.012*(w**2).sum((1,2))+.015*pars[:,4:].sum(1)
    e=objective(bank,params)
    for step,radius in enumerate([.32,.24,.18,.13,.09,.06,.04,.025,.016,.009,.005,.003,.0015]):
        rank=e.argsort()
        if step<5:
            _,pos=np.unique(bank[rank],axis=0,return_index=True)
            top=np.unique(np.r_[rank[:10],rank[np.sort(pos)[:9]]])
        else:top=rank[:10]
        pick=np.repeat(top,10)
        new=params[pick].copy()
        noise=rnd.normal(size=new.shape)*[1,1,.38,1.,1.,1.]*radius
        noise[rnd.random(noise.shape)<.32]=0.
        noise[:,4:] *= ((new[:,4:]>0) | (rnd.random((len(new),2))<.09))
        new[:,:2]*=np.exp(noise[:,:2])
        new[:,2:]+=noise[:,2:]
        new=np.clip(new,[.04,.04,.35,0.,0.,0.],[2.5,2.5,1.,1.,1.,1.])
        e=np.r_[e[top],objective(bank[pick],new)]
        params=np.concatenate([params[top],new])
        bank=bank[np.r_[top,pick]]
    j=int(e.argmin())
    return dict(ops=bank[j].tolist(),params=params[j].tolist(),features=list(range(23)))

def prune(spec,u,y):
    # Exact increase in profiled ridge objective upon dropping each feature.
    x=design(spec,u)[0].reshape(-1,23)
    inds=list(range(23))
    yy=y.reshape(-1,5)
    while len(inds)>1:
        a=x[:,inds]
        inv=np.linalg.inv(a.T@a+.005*np.eye(len(inds)))
        w=inv@(a.T@yy)
        penalty=(w*w).sum(1)/np.diag(inv)
        k=int(penalty.argmin())
        if penalty[k]>.062:break
        del inds[k]
    return dict(spec,features=inds)

@dataclass
class Model:
    spec:dict
    coef:np.ndarray
    bound:np.ndarray
    clear:bool=False
    def states(self,u):return design(self.spec,u,self.clear)[1][None,:,:,None]
    def rollout(self,u):
        return np.clip(design(self.spec,u,self.clear)[0]@self.coef,-self.bound,self.bound)

def fit(spec,u,y,clear=False):
    if 'ops' not in spec:return g.fit(spec,u,y,clear)
    x=design(spec,u,clear)[0].reshape(-1,len(spec['features']))
    w=g.linear(x,y.reshape(-1,5),.008 if len(u)<6 else .004)
    return Model(spec,w,np.maximum(1.,2.25*abs(y).max((0,1))),clear)

def cv(spec,u,y):
    pred=np.empty_like(y)
    for tr,te in g.folds(u):pred[te]=fit(spec,u[tr],y[tr]).rollout(u[te])
    return g.loss(pred,y)

def compete(u,y,seed):
    a,b,menu,log=g.prepare(u,y,seed)
    if log['fail']<2 and sum(e>.085 for e in log['e'])<2:return a,b,b,menu
    op=prune(search(u,y,seed+112),u,y)
    q=fit(op,u,y) if cv(op,u,y)<cv(b.spec,u,y) else b
    return a,b,q,menu

def scratch(u,y,seed):
    # Whole-trajectory nested comparison for a fresh receiver.
    local,options=g.shortlist(u,y,seed)
    graph=options[1][1] if len(options)>1 else g.construct(u,y,seed)[0]
    def rebuild(x,t,k):return prune(search(x,t,k+112),x,t)
    op=rebuild(u,y,seed)
    pred=np.empty_like(y)
    for i,(tr,te) in enumerate(g.folds(u)):
        spec=rebuild(u[tr],y[tr],seed+10+i)
        pred[te]=fit(spec,u[tr],y[tr]).rollout(u[te])
    expanded=min(local,(g.loss(pred,y)+.01,op),key=lambda v:v[0])
    return local,expanded,graph,op
