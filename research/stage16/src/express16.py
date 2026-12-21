"""Frozen program grammar, runtime search and separated lag and input factors."""
from dataclasses import dataclass,asdict
import numpy as np
from language15 import digest

def signal(expr,u,cache):
    if expr in cache:
        return cache[expr]
    if expr in ("x","y","clock"):
        z=(np.ones(u.shape[:2]) if expr=="clock" else u[:,:,int(expr=="y")])
    else:
        op,a,*b=expr
        v=signal(a,u,cache)
        if op in ("mul","sub","add"):
            w=signal(b[0],u,cache)
            z=v*w if op=="mul" else (v-w if op=="sub" else v+w)/2
        elif op=="abs": z=abs(v)
        elif op=="soft":z=np.tanh(2*v)
        elif op=="sq":z=v*v
        elif op=="diff":z=np.diff(v,axis=1,prepend=0)
        elif op=="prev":z=np.column_stack((np.zeros(len(v)),v[:,:-1]))
        elif op in ("leak","slow","peak","hold"):
            z=np.zeros_like(v)
            x=np.zeros(len(v))
            for i,val in enumerate(v.T):
                if op=="hold": x=np.where(val>0,1.,np.where(val<-.5,0.,x))
                elif op=="peak":x=np.maximum(abs(val),.83*x)
                else:x=(.55 if op=="leak" else .90)*x+val
                z[:,i]=x
        else: raise KeyError(op)
        z=np.clip(z,-8,8)
    cache[expr]=z
    return z


BASE=("x","y",("sq","x"),("sq","y"),("mul","x","y"),("abs","x"),("abs","y"),
      ("soft","x"),("soft","y"))
def depth(e):
    return 0 if isinstance(e,str) else 1+max(map(depth,e[1:]))

def design(expressions,u):
    seen={}
    return np.stack([signal(e,u,seen) for e in expressions],axis=2)

def delays(x):
    m,t,d=x.shape
    out=np.zeros((m,t,8,d))
    for lag in range(min(8,t)):
        out[:,lag:,lag]=x[:,:t-lag]
    return out

def ridge(x,y,penalty):
    # penalize only nonconstant columns
    xx=x.reshape(-1,x.shape[-1])
    yy=y.reshape(-1,5)
    reg=np.eye(xx.shape[1])*penalty
    reg[0,0]=1e-7
    return np.linalg.solve(xx.T@xx+reg,xx.T@yy)

def embedding(u,time,drive):
    vals=design(BASE,u)@drive.T
    lags=delays(vals)
    r=np.einsum("btid,ki->btkd",lags,time,optimize=True)
    length=np.minimum(7,np.arange(u.shape[1]))
    intercept=np.broadcast_to(np.eye(8)[length],(len(u),len(length),8))
    return np.concatenate((np.ones((*u.shape[:2],1)),r.reshape(*u.shape[:2],-1),intercept),axis=-1)

@dataclass(frozen=True)
class Factors:
    time:np.ndarray
    drive:np.ndarray
    def keys(self):
        return digest(self.time.tolist()),digest(self.drive.tolist())

def identify(u,y):
    z=design(BASE,u)
    a=delays(z).reshape(*z.shape[:2],-1)
    # Remove the response shared across trials at a given duration.
    x=(a-a.mean(0)).reshape(-1,a.shape[-1])
    target=(y-y.mean(0)).reshape(-1,5)
    k=np.linalg.solve(x.T@x+.33*np.eye(x.shape[1]),x.T@target).reshape(8,len(BASE),5)
    def span(m):
        v,s,_=np.linalg.svd(m,full_matrices=False)
        n=min(4,max(1,int((s>.11*s[0]).sum())))
        return v[:,:n].T.copy()
    return Factors(span(k.reshape(8,-1)),span(k.transpose(1,0,2).reshape(len(BASE),-1)))

@dataclass(frozen=True)
class Response:
    kind:str
    w:np.ndarray
    time:object=None
    drive:object=None
    expressions:tuple=()
    def predict(self,u):
        if self.kind=="factored":
            x=embedding(u,self.time,self.drive)
        else:x=design(self.expressions,u)
        return np.clip(x[:,-1]@self.w,-25.,25.)
    def keys(self):
        return {"law":digest(self.export())}
    def export(self):
        return dict(kind=self.kind,weights=self.w.tolist(),expressions=self.expressions,
                    time=None if self.time is None else self.time.tolist(),
                    drive=None if self.drive is None else self.drive.tolist())
    @classmethod
    def restore(cls,record):
        def tup(x):
            return tuple(map(tup,x)) if isinstance(x,list) else x
        return cls(record["kind"],np.asarray(record["weights"]),
                   *[None if record[n] is None else np.asarray(record[n]) for n in ("time","drive")],
                   tup(record["expressions"]))

def fit_pair(f,u,y):
    return Response("factored",ridge(embedding(u,f.time,f.drive),y,.065),f.time,f.drive)

def induction(u,y):
    """Generate trees conditional on the current residual. Nothing is loaded from a device."""
    cache={}
    atoms=("x","y","clock")
    unary=("soft","abs","sq","prev","diff","leak","slow","hold","peak")
    pool=list(BASE)+[("leak","clock"),("slow","clock")]
    known=set(pool)
    def extend(roots,partners):
        def add(e):
            if e not in known and depth(e)<=5:
                known.add(e)
                pool.append(e)
        for a in roots:
            for op in unary:add((op,a))
            for b in partners:
                for op in ("mul","add","sub"):add((op,a,b))
    extend(atoms,atoms[:2])
    used=["clock","x","y"]
    ret=[]
    novel=[]
    target=y.reshape(-1,5)
    total=0
    for step in range(10):
        a=np.stack([signal(e,u,cache).ravel() for e in used],axis=1)
        r=target-a@ridge(a,target,.035)
        choices=[e for e in pool if e not in used]
        b=np.stack([signal(e,u,cache).ravel() for e in choices],axis=1)
        # Orthogonal matching pursuit, penalising large trees.
        q=np.linalg.qr(a,mode="reduced")[0]
        z=b-q@(q.T@b)
        quality=np.linalg.norm(z.T@r,axis=1)/(np.linalg.norm(z,axis=0)+.14)
        quality/=np.array([1+.022*depth(e) for e in choices])
        ids=np.argsort(-quality,kind="stable")[:4]
        select=choices[ids[0]]
        used.append(select)
        if depth(select)>1:
            novel.append(select)
        if step in (1,4,7,9):
            d=design(used,u)
            ret.append(Response("program",ridge(d,y,.04),expressions=tuple(used)))
        if step<7:
            extend([choices[j] for j in ids],["x","y",*used[-2:]])
        total=len(pool)
    return ret,total

