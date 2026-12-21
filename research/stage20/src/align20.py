"""Separable command and response operators learned from input-output data."""
from base20 import *

def phi(u):
    x,y=u.transpose(2,0,1)
    return np.stack((x,y,x*x,y*y,x*y,x**3-.6*x,y**3-.6*y,x*x*y-y/3,x*y*y-x/3),-1)

def arx(u,y,r):
    # Two-lag impulse prior, structurally zero output at reset after centering.
    z=y-r.mean(0)
    last=np.concatenate((np.zeros_like(z[:,:1]),z[:,:-1]),1)
    X=lag(last,2).reshape(-1,10)
    U=lag(phi(u),2).reshape(-1,18)
    sql=np.column_stack((X,U))
    v=ridge(sql,z.reshape(-1,5),np.r_[np.repeat(.32,10),[.055,.055]+[.13]*7,[.3]*9])
    w=v[:10]
    a=v[10:].reshape(2,9,5)
    K=[]
    history=np.zeros((9,10))
    for k in range(32):
        next_y=history@w+(a[k] if k<2 else 0.)
        K.append(next_y)
        history=np.column_stack((next_y,history[:,:5]))
    return np.stack(K,1)

@dataclass
class Module:
    id:int
    f:np.ndarray
    h:np.ndarray
    carrier:object
    def fingerprint(self):
        return digest([self.id,self.f,self.h,self.carrier.export()])

def extract(i,u,y,r,carrier,rank=2,steps=3):
    # Project an ARX impulse prior to a shared action-feature subspace.
    prior=arx(u,y,r)
    f=np.linalg.svd(prior[:,:8].reshape(9,-1),full_matrices=False)[0][:,:rank]
    x=lag(phi(u),8).reshape(-1,8,9)
    z=(y-r.mean(0)).reshape(-1,5)
    for t in range(steps+1):
        h=(f.T@prior.reshape(9,-1)).reshape(rank,32,5)
        old=h[:,:8].transpose(1,0,2).reshape(-1,5)
        A=(x@f).reshape(len(z),-1)
        est=old+solve(A,z-A@old,.75)
        h[:,:8]=est.reshape(8,rank,5).transpose(1,0,2)
        if t==steps:break
        B=np.einsum('nja,bjc->ncab',x,h[:,:8]).reshape(-1,9*rank)
        f=f+solve(B,(z.ravel()-B@f.ravel()),.5).reshape(f.shape)
        f=np.linalg.qr(f)[0]
    # Normalize each factor to make the penalty independent of latent signs/units.
    h=h.reshape(rank,-1)
    q,v=np.linalg.eigh(h@h.T)
    h=((v/np.sqrt(q.clip(1e-9)))@v.T@h).reshape(rank,32,5)
    return Module(i,f,h,carrier)

def design(x,f,h):
    # x [N*T,T,9]. Matrix applied to vec(M), in action then receiver order.
    return np.einsum('nja,bjc->ncab',x@f,h[:,:x.shape[1]]).reshape(len(x)*5,-1)
@dataclass
class Bridge:
    f:np.ndarray
    h:np.ndarray
    link:np.ndarray
    zero:np.ndarray
    def rollout(self,u):
        n,t,_=u.shape
        if t>self.h.shape[1]:raise ValueError("forecast horizon exceeds 32")
        z=phi(u)@self.f@self.link
        # Contract on the time axis in small blocks for long test series.
        out=np.zeros((n,t,5))
        for j in range(t):
            out[:,j:]+=z[:,:t-j]@self.h[:,j]
        return out+self.zero

def fit(x,f,h,z,zero,reg=.006):
    B=design(x,f,h)
    M=solve(B,z.ravel(),reg).reshape(f.shape[1],len(h))
    return Bridge(f,h,M,zero)

