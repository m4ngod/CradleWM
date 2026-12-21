"""Optional predictive-state candidate. Identical queries and validation for both paths."""
from dataclasses import dataclass, replace, asdict
import numpy as np
from cwm15 import Reader, tup, batch, collect, remeasure
from language15 import digest
from unified15 import decide, Store

@dataclass(frozen=True)
class Dynamics:
    transition: tuple
    drive: tuple

    @property
    def order(self):
        return len(self.transition)

    def response(self,u,x):
        a=np.asarray(self.transition)
        z=np.broadcast_to(x[:self.order],(len(u),self.order))
        for act in u.transpose(1,0,2):
            z=z@a.T+act@self.drive
        return z[:,0:1]


@dataclass(frozen=True)
class History:
    law: Dynamics
    state: tuple
    sensor: Reader

    def predict(self,u):
        return self.sensor(self.law.response(u,self.state))

    def keys(self):
        return {k:digest(v) for k,v in asdict(self).items()}

    def export(self):
        return asdict(self)

    @staticmethod
    def restore(o):
        a,b=o["law"],o["sensor"]
        return History(Dynamics(tup(np.asarray(a["transition"])),tup(np.asarray(a["drive"]))),
                       tuple(o["state"]),Reader(tup(np.asarray(b["matrix"])),tuple(b["offset"])))


def hankel(words,signal):
    # Estimate eight impulse coefficients per input. Both arguments can affect all modes.
    design=np.zeros((len(words),8,2))
    for row,w in zip(design,words):
        if len(w):
            row[:min(8,len(w))]=w[::-1][:8]
    a=design.reshape(len(words),-1)
    for ridge in (.045,.6):
        h=np.linalg.solve(a.T@a+ridge*np.eye(16),a.T@signal).reshape(8,2)
        H=np.array([h[i:i+4].ravel() for i in range(5)])
        u,s,v=np.linalg.svd(H[:-1],full_matrices=False)
        for n in range(1,5):
            if s[n-1]<1.e-6:
                break
            t=np.sqrt(s[:n])
            obs=u[:,:n]*t
            mat=(u[:,:n].T@H[1:]@v[:n].T)/np.outer(t,t)
            # Stable extrapolation and a standard readout (first coordinate).
            mat/=max(1.,np.max(abs(np.linalg.eigvals(mat)))/.995)
            rot=np.linalg.qr(obs[:1].T,mode="complete")[0]
            mat=rot.T@mat@rot
            drive=(v[:n,:2].T*t)@rot*(obs[0]@rot[:,0])
            yield Dynamics(tup(mat),tup(drive))


def infer_initial(w,words,y):
    # The unforced response throughout the paid histories constrains an invisible initial state.
    n=w.law.order
    zero=replace(w,state=(0.,)*4)
    residual=w.sensor.inverse(y)-w.sensor.inverse(batch(zero,words))
    a=np.asarray(w.law.transition)
    design=np.array([np.linalg.matrix_power(a,len(u))[0] for u in words])
    start=np.linalg.solve(design.T@design+.002*np.eye(n),design.T@residual)
    return replace(w,state=tuple(start[:,0].tolist())+(0.,)*(4-n))


def candidates(data,words,parent=None):
    y=np.vstack((data.reset,np.stack((data.before,data.after),axis=1).reshape(-1,5)))
    assert len(words)==len(y)
    if parent is None:
        _,_,v=np.linalg.svd(y-data.reset.mean(0),full_matrices=False)
        reader=Reader(tup(v[:1]),tup(data.reset.mean(0)))
        x=(0.,)*4
    else:
        reader=parent.sensor
        x=parent.state
        yield "keep",parent
        yield "state",infer_initial(parent,words,y)
        for j in range(5):
            yield "sensor"+str(j),replace(parent,sensor=remeasure(reader,y,j))
    for law in hankel(words,reader.inverse(y)):
        yield "law",History(law,x,reader)


def loss(w,data):
    return float(abs(batch(w,data.check)-data.readings).mean())


def best(data,words,parent=None):
    choices=[]
    for name,w in candidates(data,words,parent):
        penalty=0 if name=="keep" or parent is None else .04
        cost=loss(w,data)+penalty
        choices.append((cost,name,w))
    return min(choices,key=lambda z:z[0])


def learn(observe,*,seed=15,budget=48,bank=Store(),memories=(),details=False):
    """One budget. The two searches inspect exactly the same measurements."""
    queries=[]
    def paid(u):
        queries.append(u.copy())
        return observe(u)
    data,q=collect(paid,seed,budget,active=False)
    words=queries[:-len(data.check)]
    direct,record=decide(data,bank)
    home=best(data,words)
    inc=loss(direct,data)
    options=[(inc,"direct",direct,None)]
    options.append((home[0]+.02,"build",home[2],None))
    for p in memories:
        cost,mode,w=best(data,words,p)
        options.append((cost,mode,w,p))
    val,mode,w,prior=min(options,key=lambda z:z[0])
    d=dict(q,choice=mode,forecast=val,direct=inc,temporal=home[0],before=prior.keys() if prior else {},
           after=w.keys(),order=w.law.order if isinstance(w,History) else 0,export=w.export())
    if prior is not None:
        d["changed"]=[k for k,v in w.keys().items() if prior.keys()[k]!=v]
        assert d["changed"]==([] if mode=="keep" else [mode.rstrip("01234")])
    if details:
        return w,d,direct,record,home[2],data
    return w,d

