"""Learn an operator that weights empirical order statistics of a latent stream.
The weights and gate coefficients are fitted, not selected from readout formulas.
"""
import numpy as np
from dataclasses import dataclass,asdict
from next import transport as T
import rewrite as rw
@dataclass
class Rank:
    frame:list
    modulation:list
    weights:list
    bias:float
    sort:bool
    def run(self,op,x):
        v=T.port(op,x,np.array(self.frame))*(1.+x@np.asarray(self.modulation))
        if self.sort:v=np.sort(v,axis=1)
        return v@np.array(self.weights)+self.bias
    def export(self):return asdict(self)
    def calibrate(self,op,x,y):return rw.Calibrated(self,op,*rw.affine(self.run(op,x),y))
    def chronological(self):return Rank(self.frame,self.modulation,self.weights,self.bias,False)
def load(obj):
    if 'modulation' in obj:return Rank(**obj)
    return T.load(obj)
def fit(batch):
    if len(batch)==1:
        u,x,y=batch[0];cut=36
        train=[(u,x[:cut],y[:cut])]
    else:
        assert len(batch)==8
        x=np.concatenate([d[1] for d in batch]);y=np.concatenate([d[2] for d in batch])
        cut=288;train=batch[:6]
    linear=T.teach(batch)
    choices=T.frames(train)
    best=None
    for k,U in enumerate(choices):
        z=T.traces(batch,U)
        def solve(b):
            v=np.sort(z*(1.+x@b),axis=1)
            weight,offset=T.ridge(v[:cut],y[:cut],.014)
            err=y-(v@weight+offset)
            return np.mean(err[:cut]**2)+.018*np.sum(b*b),float(np.mean(err[cut:]**2)),v
        theta=np.zeros(3)
        for width in (.4,.2,.1,.05,.025):
            for j in range(3):
                theta=min([theta,theta+width*np.eye(3)[j],theta-width*np.eye(3)[j]],
                        key=lambda b:solve(b)[0])
        _,val,Z=solve(theta)
        w,b=T.ridge(Z,y,.014)
        if best is None or val<best[0]:
            best=(val,Rank(U.tolist(),theta.tolist(),w.tolist(),b,True))
    risk,new=best
    # Dissimilar, out-of-device evidence required for expansion; no target-law ID.
    keep=(risk<.90*linear.trace['risk'] and np.sqrt(linear.trace['risk'])-np.sqrt(risk)>.05)
    return new if keep else linear,linear,new,dict(promoted=bool(keep),risk=risk,prior=linear.trace['risk'])

