"""All forecasts are rollouts of the same editable state space. NumPy required."""
from dataclasses import dataclass,replace
import numpy as np
import hashlib,json
from synth17 import generate,evaluate,structure

def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'),
        default=lambda a:a.tolist())
def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()

# Initial amplitudes of a fixed two-place delay line and a leaky register.
# These enter the state transition; no time-indexed output correction.
def pulse(t):
    a=np.arange(t)
    return np.stack((a==0,a==1,.9**a),axis=1)

def lift(u):
    a,b=u[...,0],u[...,1]
    return np.stack((a,b,.5*a*a,.5*b*b,.5*a*b,.34*a**3,.34*b**3,.34*a*a*b,.34*a*b*b),-1)

def history(x,p):
    n,t,d=x.shape
    z=np.pad(x,((0,0),(p-1,0),(0,0)))
    return np.stack([z[:,p-1-i:p-1-i+t] for i in range(p)],2)

def ridge(x,y,reg):
    return np.linalg.solve(x.T@x+np.diag(np.broadcast_to(reg,x.shape[1])),x.T@y)

def raw(X,W,b,ex,E,U):
    z=X@W+b
    if ex:z+=evaluate(ex,X[:,:5],U)@E
    return z

@dataclass(frozen=True)
class Unit:
    # w = transition on the canonical lag state. b = constant force.
    # drive maps raw input features to a learned space, link injects them.
    w:np.ndarray
    b:np.ndarray
    drive:np.ndarray
    link:np.ndarray
    state:np.ndarray
    sensor:np.ndarray
    ex:list
    E:np.ndarray
    def parts(self):
        return dict(time=(self.w,self.b,self.ex,self.E),drive=self.drive,
                    link=self.link,state=self.state,sensor=self.sensor)
    def keys(self):
        return {k:digest(v) for k,v in self.parts().items()}
    def export(self):
        return self.__dict__
    @staticmethod
    def restore(d):
        return Unit(**{k:(v if k=='ex' else np.asarray(v,float).reshape(-1,5) if k=='E'
                          else np.asarray(v,float)) for k,v in d.items()})
    def rollout(self,u,stats=False):
        n,t,_=u.shape
        p=len(self.w)//5
        actions=history(lift(u)@self.drive,p).reshape(n,t,-1)@self.link
        force=actions+(pulse(t)@self.state+self.b)
        x=np.zeros((n,p*5))
        out=np.empty((n,t,5))
        clipped=0
        for i in range(t):
            z=raw(x,self.w,force[:,i],self.ex,self.E,u[:,i])
            if stats:clipped+=int((np.abs(z)>16.).sum())
            out[:,i]=np.clip(z,-16.,16.)
            if p>1:x[:,5:]=x[:,:-5].copy()
            x[:,:5]=out[:,i]
        y=out*self.sensor[1]+self.sensor[0]
        return (y,clipped) if stats else y
    def remove(self,j):
        return replace(self,ex=self.ex[:j]+self.ex[j+1:],E=np.delete(self.E,j,axis=0))

def batch(u,y,sensor,p):
    z=(y-sensor[0])/sensor[1]
    n,t=len(u),u.shape[1]
    X=history(np.concatenate((np.zeros_like(z[:,:1]),z[:,:-1]),1),p).reshape(n*t,-1)
    A=history(lift(u),p).reshape(n*t,p,9)
    return X,A,u.reshape(-1,2),z.reshape(-1,5)

def project(A,Q):
    return (A@Q).reshape(len(A),-1)

def train(data,p,r,degree,sensor,ex=None,drive=None,state=None):
    X,A,U,Y=data
    ex=ex or []
    startup=np.tile(pulse(8),(len(X)//8,1))
    learn=state is None
    if not learn:Y=Y-startup@state
    Q=np.eye(9)[:,:degree] if drive is None else drive
    a=project(A,Q)
    e=evaluate(ex,X[:,:5],U)
    f=np.column_stack((X,np.ones(len(X)),a,e))
    pen=np.r_[np.repeat(r,len(X.T)),1.2,np.tile(np.repeat(.065,Q.shape[1]),p),
               np.repeat(.32,len(ex))]
    if learn:
        f=np.column_stack((f,startup))
        pen=np.r_[pen,.22,.32,1.5]
    # Later input lags have lower prior weight than the instantaneous command.
    pen[X.shape[1]+1+Q.shape[1]:X.shape[1]+1+a.shape[1]]*=3.5
    v=ridge(f,Y,pen)
    if learn:
        state=v[-3:]
        v=v[:-3]
    h=X.shape[1];w=v[:h];b=v[h];B=v[h+1:h+1+a.shape[1]];E=v[h+1+a.shape[1]:]
    if drive is None:
        d=B.reshape(p,degree,5)
        l,s,_=np.linalg.svd(d.transpose(1,0,2).reshape(degree,-1),full_matrices=False)
        rank=min(degree,max(2,min(5,int((s>.095*s[0]).sum()))))
        Q=Q@l[:,:rank]
        B=(l[:,:rank].T@d).reshape(-1,5)
    return Unit(w,b,Q,B,state,sensor,ex,E)

def residual(m,data):
    X,A,U,Y=data
    return Y-raw(X,m.w,m.b,m.ex,m.E,U)-project(A,m.drive)@m.link-np.tile(pulse(8)@m.state,(len(X)//8,1))

def calibrate(m,u,y,yhat):
    # Five single-channel alternatives. The offset at reset stays unchanged.
    z=yhat-m.sensor[0]
    r=y-m.sensor[0]
    gain=np.clip(((z*r).sum((0,1))+.025)/((z*z).sum((0,1))+.025),-4,4)
    for j in range(5):
        a=m.sensor.copy()
        a[1,j]*=gain[j] if abs(gain[j])>.12 else .12
        yield replace(m,sensor=a)

def start(m,data):
    r=residual(m,data).reshape(-1,8,5)
    delta=ridge(pulse(8),r.mean(0),np.array([.015,.04,.04]))
    return replace(m,state=m.state+delta)

def correct_start(m,y,forecast):
    # Impulse responses map a change of the three initial registers to a trace.
    # Linearization uses the lag map. Nonlinear programs run normally at validation.
    M=np.zeros((15,len(m.w)))
    jac=[]
    for s in pulse(8):
        d=M@m.w+np.kron(s[:,None],np.eye(5))
        jac.append(d.T)
        M=np.column_stack([d,M[:,:-5]])
    err=((y-forecast)/m.sensor[1]).mean(0)
    delta=ridge(np.vstack(jac),err.ravel(),np.repeat([.07,.14,.45],5))
    return replace(m,state=m.state+delta.reshape(3,5))

def wire(m,driver,data):
    X,A,U,Y=data
    z=Y-raw(X,m.w,m.b,m.ex,m.E,U)-np.tile(pulse(8)@m.state,(len(X)//8,1))
    T=project(A,driver.drive)
    B=ridge(T,z,np.repeat([.025]+[.12]*(A.shape[1]-1),driver.drive.shape[1]))
    return replace(m,drive=driver.drive,link=B)

def edit_node(m,data):
    # Alter just one residual node of an archived program; all other weights fixed.
    X,A,U,Y=data
    base=residual(m,data)
    values=evaluate(m.ex,X[:,:5],U)
    gain=[float(np.linalg.norm(values[:,i,None]*m.E[i])) for i in range(len(m.ex))]
    j=int(np.argmin(gain))
    left=m.remove(j)
    target=base+values[:,j,None]*m.E[j]
    expr=generate(X[:,:5],U,target)[:1]
    if not expr:return left,j
    val=evaluate(expr,X[:,:5],U)
    E=ridge(val,target,.32)
    return replace(left,ex=left.ex+expr,E=np.vstack((left.E,E))),j

