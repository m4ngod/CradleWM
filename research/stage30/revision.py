"""The learner receives only commands, past readings and the fitted parent.
One edit has no access to validation, new sensors, evaluation paths or mode.
"""
import numpy as np
from legacy import linear, solve, state, instant, forward
from learner import memory, split, extend
PEN=.01
SHRINK=.025
def gates(x,knots,ids):
    a=knots[ids//16]
    r=np.maximum(x@a[:,:2].T-a[:,2],0.)
    out=np.empty_like(r)
    for i,k in enumerate(ids%16):
        v=r[...,i]
        if k<4:out[...,i]=[v,v*v,v**3,np.sqrt(v)][k]
        elif k<10:out[...,i]=np.tanh((.5,1.,1.7,2.5,4.,8.)[k-4]*v)
        else:out[...,i]=v/(1+(.25,.5,1.,2.,4.,8.)[k-10]*v)
    return out
def conditional(x,H,theta):
    # Generate a new retention law for each selected feature, including delayed outputs.
    z=np.zeros((len(x),len(H)));v=np.maximum(x@H[:,:2].T-H[:,2],0.)
    result=np.empty_like(v);rho=H[:,3]+theta[:,0];beta=theta[:,1]
    for t in range(x.shape[1]):
        drive=v[:,t]**H[:,4]
        rate=np.clip(rho+beta*np.tanh(v[:,t]),-.98,.98)
        raw=rate*z+drive
        saturated=H[:,5]==1
        nxt=np.where(saturated,np.tanh(1.7*raw),raw)
        rest=np.where(saturated,np.tanh(1.7*drive),drive)
        result[:,t]=np.where(H[:,5]==2,z,nxt-rest)
        z=nxt
    return result

class Map:
    def __init__(self,kind,knots,ids=(),H=(),theta=None):
        self.kind=kind
        self.ids=np.asarray(ids,int)
        self.K=knots[self.ids//16] if len(self.ids) else np.empty((0,6))
        self.H=np.array(H,float).reshape(-1,6)
        self.theta=theta
    def record(self):
        return dict(kind=self.kind,ids=self.ids.tolist(),knots=self.K.tolist(),
                    H=self.H.tolist(),theta=None if self.theta is None else self.theta.tolist())
    def __call__(self,x):
        if self.kind=='affine':return x[:,:,:0]
        if self.kind=='prior':return state(x,self.H)
        a=gates(x,self.K,np.arange(len(self.ids))*16+self.ids%16)
        if self.kind=='instant':return a
        if self.kind=='reset':m=np.zeros((*x.shape[:2],len(self.H)))
        elif self.theta is None:m=memory(x,self.H)
        else:m=conditional(x,self.H,self.theta)
        return np.concatenate((a,m),axis=-1)
class Rule:
    def __init__(self,name,cl,map_,a,b):
        self.name=name;self.cl=cl;self.map=map_;self.a=a;self.b=b
    def predict(self,x):return linear(x)@self.a+self.map(x)@self.b
def originals(obj):
    K=obj.knots
    return [Rule('affine',0,Map('affine',K),obj.a,np.empty((0,5))),
            Rule('initial_i',1,Map('instant',K,obj.gids),obj.a,obj.b1),
            Rule('initial_h',2,Map('history',K,obj.gids,obj.H),obj.a,obj.b2),
            Rule('prior',int(len(obj.old)>0)+int(np.any(obj.old[:,3]!=0)),Map('prior',K,H=obj.old),obj.a,obj.bold)]

def augmented(v):
    """Last four paths are two aligned pairs, only used on the fit side."""
    h=split(v[-4:].reshape(2,2,8,-1))[1]
    return np.concatenate((v,h/np.sqrt(2)),axis=0).reshape(-1,v.shape[-1])
def revise_law(x,X,H,Y):
    # Variable projection: residualize each derivative on the current linear span.
    theta=np.zeros((6,2))
    def evaluate(t):
        F=np.column_stack((X,augmented(conditional(x,H,t))))
        B=solve(F,Y)
        err=Y-F@B
        obj=np.sum(err**2)+PEN*np.sum(B**2)+SHRINK*np.sum(t**2)
        return obj,F,B,err
    best,F,B,E=evaluate(theta)
    seq=[best]
    for _ in range(3):
        cols=[]
        Q=np.linalg.qr(np.vstack([F,.1*np.eye(12)]),mode='reduced')[0][:len(F)]
        for d in range(2):
            step=np.zeros_like(theta);step[:,d]=1e-5
            delta=augmented((conditional(x,H,theta+step)-conditional(x,H,theta-step))/(2.e-5))
            delta=delta-Q@(Q.T@delta)
            cols.append((delta[:,None,:]*B[6:].T[None,:,:]).reshape(-1,6))
        J=np.column_stack(cols)
        dt=np.linalg.solve(J.T@J+(SHRINK+.01)*np.eye(12),J.T@E.ravel()-SHRINK*theta.T.ravel())
        dt=np.clip(dt.reshape(2,6).T,-.30,.30)
        found=False
        for scale in (1.,.5,.25,.125):
            t=theta+scale*dt
            t[:,0]=np.clip(H[:,3]+t[:,0],-.98,.98)-H[:,3]
            t[:,1]=np.clip(t[:,1],-.8,.8)
            e=evaluate(t)
            if e[0]<best-1.e-12:
                theta=t;best,F,B,E=e;found=True;break
        seq.append(best)
        if not found:break
    return theta,B,seq

def revise(obj,W,x0,y0,q,o,parents,controls=False):
    x=np.concatenate((x0,q.reshape(4,8,2)))
    y=np.concatenate((y0,o.reshape(4,8,5)))
    Y=augmented(y-linear(x)@obj.a)
    G=augmented(instant(x,W));knots=obj.knots
    ids=np.array(forward(G,Y)[0])
    X=G[:,ids]; lib=W[W[:,3]!=0]
    Z=augmented(memory(x,lib))
    hid=extend(X,Z,Y,6)
    H=lib[hid]
    F=np.column_stack([X,Z[:,hid]])
    def build(name,cl,m,B):return Rule(name,cl,m,obj.a,B)
    res={}
    for p in parents[1:3]:
        res['refit'+str(p.cl)]=build('refit'+str(p.cl),p.cl,p.map,solve(augmented(p.map(x)),Y))
    res['edit_i']=build('edit_i',1,Map('instant',knots,ids),solve(X,Y))
    res['reselect']=build('reselect',2,Map('history',knots,ids,H),solve(F,Y))
    theta,B,seq=revise_law(x,X,H,Y)
    res['edit_h']=build('edit_h',2,Map('history',knots,ids,H,theta),B)
    if controls:
        keep=np.setdiff1d(np.arange(768),ids)
        more=keep[extend(X,G[:,keep],Y,6)]
        g=np.concatenate((ids,more))
        res['instant12']=build('instant12',1,Map('instant',knots,g),solve(G[:,g],Y))
        m=Map('reset',knots,ids,H)
        res['reset']=build('reset',1,m,solve(augmented(m(x)),Y))
    return res,np.asarray(seq)
def local_fit(map_,x,y):
    B=np.concatenate((linear(x),map_(x)),axis=-1)
    w=solve(B,y)
    return w
def local_cv(map_,x,y):
    B=np.concatenate((linear(x),map_(x)),axis=-1)
    return np.mean([abs(B[j]@solve(B[np.arange(3)!=j],y[np.arange(3)!=j])-y[j]).mean() for j in range(3)])
def rebuild(W,x,y):
    # Local reconstruction uses the public calibration commands only to form dictionary support.
    a=solve(linear(x),y,.008);R=y-linear(x)@a
    G=instant(x,W);g=np.array(forward(G,R)[0])
    lib=W[W[:,3]!=0];Z=memory(x,lib)
    ids=extend(G[:,:,g],Z,R,6)
    return Map('history',W[::16],g,lib[ids])
def nested_cv(W,x,y):
    losses=[]
    for j in range(3):
        k=np.arange(3)!=j
        m=rebuild(W,x[k],y[k])
        B=np.concatenate((linear(x),m(x)),axis=-1)
        losses.append(abs(B[j]@solve(B[k],y[k])-y[j]).mean())
    return np.mean(losses),rebuild(W,x,y)

