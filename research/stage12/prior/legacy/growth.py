"""Induce one re-usable unary function at an inferred position from scalar supervision."""
from dataclasses import dataclass,asdict
from runtime import np,SD
from sites10 import trace

def design(u,n,width):
    centers=np.linspace(-2.,2.,n)
    r=np.exp(-.5*((u[...,None]-centers)/width)**2)
    return np.concatenate([np.ones_like(u)[...,None],u[...,None],r],axis=-1)
def known(u):
    return [u,u*u,abs(u),np.tanh(u),u**3,np.tanh(2*u),u*abs(u),np.sqrt(abs(u))]
@dataclass
class Curve:
    scale:float
    n:int
    width:float
    coefficients:list
    def __call__(self,z):
        if self.n==0:return np.interp(z,np.linspace(-2.,2.,len(self.coefficients)),self.coefficients)
        u=z/self.scale
        if self.n<0:return known(u)[-self.n-1]
        return design(u,self.n,self.width)@np.asarray(self.coefficients)
@dataclass
class Proposal:
    site:int
    curve:Curve
    gain:float
    level:float
    bias:float
    risk:float
    source:int=-1
    def call(self,c):
        return self.bias+(c.w[self.site]*(self.level+self.gain*self.curve(c.z[self.site]))).sum(1)
    def __call__(self,A):return self.call(trace(A))
    def export(self):return asdict(self)
    @classmethod
    def load(cls,record):
        return cls(**dict(record,curve=Curve(**record['curve'])))

def solve(F,y,reg):
    """Leave-one-out squared error conditional on design and feature scale."""
    mu=F.mean(1,keepdims=True)
    X=F-mu
    Xt=X.swapaxes(1,2)
    K=Xt@X+reg*np.eye(X.shape[-1])
    H=X@np.linalg.inv(K)
    b=(H.swapaxes(1,2)@y)
    residual=(X@b[...,None])[...,0]-(y-y.mean())
    diag=(X*H).sum(2)+1./len(y)
    cv=np.mean((residual/np.maximum(1.-diag,.01))**2,axis=1)
    intercept=y.mean()-(mu[:,0]*b).sum(1)
    return cv,b,intercept
def pick(c,y):
    z,w=c.z,c.w
    scale=np.maximum(.0001,np.sqrt((z*z).mean((1,2))))
    u=z/scale[:,None,None]
    terminal=np.array([k=='readout' for name,k in c.info])
    def flexible(n,width):
        V=(w[...,None]*design(u,n,width)).sum(2)
        power=np.maximum(1.e-10,V.var(1).sum(1)/V.shape[2])
        cv,b,a=solve(V,y,(.027*power)[:,None,None])
        def model(i):
            return Proposal(int(i),Curve(float(scale[i]),n,width,b[i].tolist()),1.,0.,float(a[i]),float(cv[i]))
        return [model(cv.argmin()),model(np.where(terminal,cv,np.inf).argmin())]
    options=[flexible(n,v) for n,v in [(5,1.05),(9,.55),(13,.32),(17,.208)]]
    result={k:min([o[j] for o in options],key=lambda r:r.risk) for j,k in enumerate(('grow','readout'))}
    result['fixed']=best_shape(c,y,known(u),scale)
    return result

def best_shape(c,y,shapes,scale=None,all_models=False):
    # The extra sum(w) column accounts for the non-identifiable baseline of F.
    # Preserve the frozen function's exact values and parameters.
    W=c.w.sum(2)
    def fit(i,d):
        V=np.stack([(c.w*d).sum(2),W],axis=2)
        std=np.maximum(V.std(1),1e-6)
        cv,b,a=solve(V/std[:,None,:],y,.015)
        b=b/std
        j=int(cv.argmin())
        curve=shapes[i] if scale is None else Curve(float(scale[j]),-i-1,0.,[])
        return Proposal(j,curve,*map(float,[*b[j],a[j],cv[j]]),i if scale is None else -1)
    candidates=[fit(i,s(c.z) if scale is None else s) for i,s in enumerate(shapes)]
    if all_models:return candidates
    return min(candidates,key=lambda m:m.risk,default=None)
def select(c,y,curves=()):
    options=pick(c,y)
    if curves:
        options['memory']=best_shape(c,y,curves)
        # A negative control keeps the number of calls and parameters.
        wrong=[Curve(1.,0,0.,np.roll(q.coefficients,61).tolist()) for q in curves]
        options['miswired']=best_shape(c,y,wrong)
    return options
