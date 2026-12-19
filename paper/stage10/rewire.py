"""Automated changes of spatial input wiring at previously traced sites."""
from dataclasses import dataclass
from runtime import np,lru_cache
from sites10 import trace
from growth import solve,design,Curve
def streams(x):
    return np.stack([x,np.diff(x,axis=1,prepend=x[:,:1]),x.cumsum(1)])
@lru_cache(None)
def links():
    # Only reuse sites where the edited argument is a linear temporal
    # transformation of one observed channel. Infer it by black-box fingerprint.
    x=np.random.default_rng(51292).uniform(-1.,1.,(14,8,3))
    c=trace(x); keep={}
    for p,u in enumerate(streams(x)):
        for j,z in enumerate(c.z):
            if not any(np.allclose(z,u[:,:,k],rtol=0,atol=1.e-12) for k in range(3)):continue
            w=c.w[j].ravel()
            if np.linalg.norm(w)<1e-8:continue
            key=p,tuple(np.round(w/np.linalg.norm(w),8))
            keep.setdefault(key,(p,j))
    return np.array(list(keep.values()))
@lru_cache(None)
def start():
    # No target directions supplied. Even the planar grid is offset.
    g=np.random.default_rng(14342)
    v=g.normal(size=(22,3));v/=np.linalg.norm(v,axis=1,keepdims=True)
    a=(np.arange(10)+.137)*np.pi/10
    plane=np.c_[np.cos(a),np.sin(a),np.zeros_like(a)]
    return np.concatenate([v,*[np.roll(plane,i,axis=1) for i in range(3)]])
@dataclass
class Wiring:
    p:int
    site:int
    q:np.ndarray
    curve:Curve
    bias:float
    risk:float
    def __call__(self,x):
        c=trace(x);Z=streams(x)[self.p]@self.q
        return self.bias+(c.w[self.site]*self.curve(Z)).sum(1)
def search(x,y):
    weights=trace(x).w
    V=streams(x);L=links();Q=start()
    def material(ix,q):
        u=V[L[ix,0]]
        z=np.einsum('ijkl,il->ijk',u,q)
        return z,weights[L[ix,1]]
    def rank(F,y):
        power=np.maximum(1.e-9,F.var(1).mean(1))
        return solve(F,y,.027*power[:,None,None])
    def score(ix,q):
        z,w=material(ix,q)
        sd=np.maximum(.001,np.sqrt((z*z).mean((1,2))))
        u=z/sd[:,None,None]
        # A low-order screen before numerical response fitting.
        a=[w]
        for i in range(4):a.append(a[-1]*u)
        F=np.stack([v.sum(2) for v in a],axis=2)
        return rank(F,y)[0]
    def refine(ix,q):
        z,w=material(ix,q)
        sd=np.maximum(.001,np.sqrt((z*z).mean((1,2))))
        u=z/sd[:,None,None]
        candidates=[]
        for n,width in [(5,1.05),(9,.55),(13,.32)]:
            F=(w[...,None]*design(u,n,width)).sum(2)
            cv,b,a=rank(F,y)
            candidates.append((cv,b,a,n,width))
        choice=np.argmin(np.array([c[0] for c in candidates]),0)
        ans=[]
        for i,k in enumerate(choice):
            cv,b,a,n,width=candidates[k]
            ans.append((float(cv[i]),int(ix[i]),q[i],Curve(float(sd[i]),n,width,b[i].tolist()),float(a[i])))
        return ans
    full_ix=np.repeat(np.arange(len(L)),len(Q))
    full_q=np.tile(Q,(len(L),1))
    errs=np.concatenate([score(full_ix[t:t+256],full_q[t:t+256]) for t in range(0,len(full_ix),256)])
    cand=np.unique(np.r_[np.argsort(errs)[:48],np.arange(len(L))*len(Q)+np.argmin(errs.reshape(len(L),-1),1)])
    best=refine(full_ix[cand],full_q[cand])
    def model(record):
        loss,i,q,f,b=record
        return Wiring(*map(int,L[i]),q,f,b,loss)
    fixed=model(min(best,key=lambda t:t[0]))
    for step in (.125,.054,.022,.009):
        now=[]
        for r in sorted(best,key=lambda a:a[0]):
            if all(r[1]!=z[1] or abs(r[2]@z[2])<np.cos(step) for z in now):now.append(r)
            if len(now)==5:break
        ix=[];directions=[]
        for _,i,v,_,_ in now:
            e=np.cross(v,np.eye(3)[np.argmin(abs(v))]);e/=np.linalg.norm(e)
            a=np.arange(12)*np.pi/6.
            q=np.cos(step)*v+np.sin(step)*(np.cos(a[:,None])*e+np.sin(a[:,None])*np.cross(v,e))
            ix.extend([i]*len(q));directions.extend(q)
        best+=refine(np.asarray(ix),np.asarray(directions))
    return model(min(best,key=lambda t:t[0])),fixed
