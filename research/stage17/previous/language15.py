"""Transition learner with an expandable scalar operation table. NumPy only."""
from dataclasses import dataclass, asdict
import hashlib, json
import numpy as np

GRID = np.linspace(-1.45,1.45,25)
DIRECTIONS = np.column_stack((np.cos(np.arange(16)*np.pi/16),np.sin(np.arange(16)*np.pi/16)))


def digest(data):
    b = json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class Primitive:
    # A stored operation has no names or identifiers for the apparatus.
    values: tuple

    def __call__(self, v):
        return np.interp(v, GRID, self.values)

    @property
    def key(self):
        return digest(self.values)


@dataclass(frozen=True)
class Law:
    basis: str
    weights: tuple
    op: object = None
    direction: tuple = ()

    def __call__(self,z,u):
        a=basic(z,u,self.basis)
        if self.op is not None:
            a=np.column_stack((a,self.op(u @ np.asarray(self.direction))))
        return np.clip(a @ np.asarray(self.weights), -15., 15.)

    @property
    def key(self):
        return digest(asdict(self))


def basic(z,u,mode):
    v=np.column_stack((z,u))
    a=np.column_stack((np.ones(len(z)),v))
    if mode=="linear":
        return a
    if mode=="control":
        return np.column_stack((a,u**2,u[:,0]*u[:,1],abs(u)))
    if mode=="second":
        i,j=np.triu_indices(v.shape[1])
        return np.column_stack((a,v[:,i]*v[:,j]))
    raise ValueError(mode)


def solve(a,y,ridge=.16):
    # Regularize all slopes, leave the intercept unpenalized.
    penalty=np.eye(a.shape[1])*ridge
    penalty[0,0]=1.e-7
    inv=np.linalg.solve(a.T@a+penalty, a.T)
    coef=inv@y
    h=(a*inv.T).sum(1)
    loo=np.mean(((a@coef-y)/np.maximum(1-h[:,None],.06))**2)
    return tuple(map(tuple,coef.tolist())),float(loo)


def fixed_candidates(z,u,y):
    out=[]
    for k in ("linear","control","second"):
        w,r=solve(basic(z,u,k),y)
        out.append((r,Law(k,w)))
    return sorted(out,key=lambda v:v[0])


def hats(v):
    return np.maximum(1-np.abs(v[:,None]-GRID[None,:])/(GRID[1]-GRID[0]),0.)


def discover(z,u,y):
    """Find a one-dimensional response in the residual of a linear law.
    Fit vector corrections, remove their affine part and extract a reusable
    unit-norm shape. A direction is stored at the call site, not in the table.
    """
    base=basic(z,u,"linear")
    q=np.linalg.pinv(base,rcond=1e-6)
    residual=y-base@(q@y)
    diff=np.diff(np.eye(len(GRID)),2,axis=0)
    line=np.column_stack((np.ones(len(GRID)),GRID))
    best=None
    for d in DIRECTIONS:
        b=hats(u@d)
        r=b-base@(q@b)
        gram=r.T@r
        for smooth in (.07,1.2,24.):
            smoother=np.linalg.solve(gram+smooth*(diff.T@diff)+.002*np.eye(len(GRID)),r.T)
            correction=smoother@residual
            correction-=line@np.linalg.lstsq(line,correction,rcond=None)[0]
            vec,s,_=np.linalg.svd(correction,full_matrices=False)
            if not s.size or s[0] < 1.e-6:
                continue
            v=vec[:,0]
            v*=np.sign(v[abs(v).argmax()])*np.sqrt(len(v))
            op=Primitive(tuple(v.tolist()))
            a=np.column_stack((base,op(u@d)))
            w,_=solve(a,y)
            complexity=(base.shape[1]+(r*smoother.T).sum())
            gcv=np.mean((a@w-y)**2)/max(.15,1-complexity/len(a))**2
            if best is None or gcv<best[0]:
                best=(gcv,Law("linear",w,op,tuple(d.tolist())))
    return None if best is None else best[1]


def call_library(z,u,y,library):
    """Reuse unchanged numeric operations. Only binding and linear weights refit."""
    a=basic(z,u,"linear")
    best=None
    for op in library:
        for d in np.concatenate((DIRECTIONS,-DIRECTIONS)):
            w,r=solve(np.column_stack((a,op(u@d))),y)
            if best is None or r<best[0]:
                best=(r,Law("linear",w,op,tuple(d.tolist())))
    return None if best is None else best[1]

