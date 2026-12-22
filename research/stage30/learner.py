"""CradleWM 28. Three executable rivals, crossed action blocks and a separated audit.
This module is blind to system, setting, mode, apparatus, reference and test data.
"""
import numpy as np
from math import lgamma, log, exp
from legacy import state, solve, make_bank, linear, loss, forward, instant, sparse
SD=.035
def chi_cut(n,tail=.025):
    """Univariate chi-square quantile via gamma survival recurrence."""
    # Starting at 1 or 1/2, advance to shape n / 2.
    from math import erfc
    def sf(x):
        t=x/2.
        a=.5 if n%2 else 1.
        p=erfc(t**.5) if a==.5 else exp(-t)
        while a<n/2:
            p+=exp(a*log(t)-t-lgamma(a+1));a+=1
        return p
    lo,hi=0.,float(n)*8+50
    for _ in range(70):
        mid=(lo+hi)/2
        if sf(mid)>tail:lo=mid
        else:hi=mid
    return hi
LEVELS={n:(chi_cut(5*(8*n-3)),chi_cut(40*n)) for n in (1,4)}

def acquire(train,readings,pools,noise,measure):
    """Identical ten fitting paths and six-column rival as in the 27E history arm."""
    a=solve(linear(train),readings,.008)
    scout=make_bank(train,True);W=make_bank(train,False)
    den=np.full(len(scout),.2)
    seq=[];obs=[];ids=[]
    for j,c in enumerate(pools[:4]):
        z=state(c.reshape(-1,8,2),scout).reshape(len(c),2,8,-1)
        dh=z[:,0,-3:]-z[:,1,-3:]
        n=int(np.argmax(np.mean((dh**2).sum(1)/den,axis=1)))
        den+=(z[n]**2).sum((0,1))
        ids.append(n);seq.extend(c[n]);obs.extend(measure(c[n])+noise[2*j:2*j+2])
    x=np.asarray(seq);y=np.asarray(obs)
    one,b=sparse(x,y-linear(x)@a,W,1)
    c=pools[4];z=state(c.reshape(-1,8,2),one)@b
    z=z.reshape(len(c),2,8,5)
    n=int(np.argmax(((z[:,0,-3:]-z[:,1,-3:])**2).sum((1,2))))
    m=c[n];obs=measure(m)+noise[8:10]
    residual=obs-linear(m)@a
    err=min(np.linalg.norm(residual),np.linalg.norm(residual-state(m,one)@b))
    wide=err>.05*np.sqrt(80)+SD*np.sqrt(80+2*np.sqrt(80*np.log(20))+2*np.log(20))
    return a,W,np.concatenate((x,m)),np.concatenate((y,obs)),np.array(ids+[n]),wide
def memory(x,w):
    """Subtract one-step output from the same state computation, fixing h(0,u)=0."""
    z=state(x,w)
    return z-state(x.reshape(-1,1,2),w).reshape(z.shape)

def extend(X,Z,residual,k):
    """Forward ridge selection of memory coordinates conditional on the instant basis."""
    X=X.reshape(-1,X.shape[-1]);Z=Z.reshape(len(X),-1)
    R=residual.reshape(-1,5);chosen=[]
    for _ in range(k):
        B=np.column_stack((X,Z[:,chosen]));p=B.shape[1]
        q=np.linalg.qr(np.vstack((B,.1*np.eye(p))),mode='reduced')[0][:len(X)]
        t=q.T@Z
        num=Z.T@R-t.T@(q.T@R)
        gains=(num*num).sum(1)/(.01+(Z*Z).sum(0)-(t*t).sum(0))
        gains[chosen]=-np.inf
        chosen.append(int(gains.argmax()))
    return chosen
class Rivals:
    def __init__(self,a,W,x,y,wide):
        self.a=a;resid=y-linear(x)@a
        self.old,self.bold=sparse(x,resid,W,6 if wide else 1)
        G=instant(x,W)
        ids,_=forward(G,resid)
        self.gids=np.array(ids);self.knots=W[::16]
        X=G[:,:,ids];self.b1=solve(X,resid)
        bank=W[W[:,3]!=0]
        Z=memory(x,bank)
        self.hids=extend(X,Z,resid,6)
        self.H=bank[self.hids]
        self.b2=solve(np.concatenate((X,Z[:,:,self.hids]),-1),resid)
    def features(self,x):
        # Evaluate only the six chosen nonlinear features at prediction time.
        a=self.knots[self.gids//16]
        r=np.maximum(x@a[:,:2].T-a[:,2],0)
        out=np.empty_like(r)
        for j,k in enumerate(self.gids%16):
            z=r[:,:,j]
            if k<4:v=[z,z*z,z*z*z,np.sqrt(z)][k]
            elif k<10:v=np.tanh((.5,1.,1.7,2.5,4.,8.)[k-4]*z)
            else:v=z/(1+(.25,.5,1.,2.,4.,8.)[k-10]*z)
            out[:,:,j]=v
        m=memory(x,self.H)
        return [out[:,:,:0],out,np.concatenate((out,m),-1),state(x,self.old)]
    def predict(self,x):
        F=self.features(x);p=linear(x)@self.a
        return np.stack([p,p+F[1]@self.b1,p+F[2]@self.b2,p+F[3]@self.bold])
    def receiver(self,x,y,tests):
        """Each recipient fits a direct local readout and can decline its sole offer."""
        fields=self.features(x);testfields=self.features(tests)
        cv=[];raw=[]
        for f,g in zip(fields,testfields):
            p=np.concatenate((linear(x),f),-1)
            q=np.concatenate((linear(tests),g),-1)
            cv.append(np.mean([np.abs(p[i]@solve(p[np.arange(3)!=i],y[np.arange(3)!=i])-y[i]).mean() for i in range(3)]))
            raw.append(q[:,-1]@solve(p,y))
        cv=np.array(cv)
        return np.array(raw),cv,cv+.004<cv[0]

def crossed(first):
    """Two reset paths AB and BA, each block consisting of four commands."""
    return np.stack((first,np.roll(first,4,axis=-2)),axis=-3)
def split(o):
    left=o[...,0,:,:];right=np.roll(o[...,1,:,:],4,axis=-2)
    return (left+right)/2,left-right
def lack(x,b):
    # batch of n x 2 input columns and n x 5 sensor means
    X=np.concatenate((np.ones((*x.shape[:-1],1)),x),-1)
    Q=np.linalg.qr(X,mode='reduced')[0]
    e=b-Q@(Q.swapaxes(-1,-2)@b)
    return (e*e).sum((-2,-1))
def query(models,pools):
    p=models.predict(pools.reshape(-1,8,2))[:3].reshape(3,4,32,2,8,5)
    means,h=split(p);level=2*lack(pools[:,:,0],means[1])/SD**2
    delayed=(h[2]**2).sum((-1,-2))/(2*SD**2)
    s=((p[0]-p[1])**2+(p[0]-p[2])**2+(p[1]-p[2])**2).sum((-3,-2,-1))
    # Greedy design using predicted noncentrality of the two tests on each pair.
    ids=[];g=t=0.
    for a,b in zip(level,delayed):
        i=int(np.argmax(np.log1p(g+a)+np.log1p(t+b)))
        ids.append(i);g+=a[i];t+=b[i]
    return dict(active=np.array(ids),random=np.zeros(4,int),full=s.argmax(1),history=delayed.argmax(1),level=level.argmax(1)),p
def assess(x,y,p):
    avg,h=split(y)
    t1=2*lack(x[:,0].reshape(-1,2),avg.reshape(-1,5))/SD**2
    t2=(h*h).sum()/(2*SD**2)
    a,b=LEVELS[len(y)]
    diagnosis=2 if t2>b else int(t1>a)
    err=loss(p-y).mean(1)
    action=int(np.argmin(err[:diagnosis+1]))
    return diagnosis,action,int(err.argmin()),t1,t2,err
