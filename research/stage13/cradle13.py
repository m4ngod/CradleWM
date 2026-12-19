"""CradleWM 13. Sensor-only public API, with two explicit interface choices.
No simulator access. A digital observation includes a reset and an endpoint.
A continuous input is a calibrated signed displacement measured in mm.
"""
from discover import Program, learn, compile_graph, label
from value import Store,words
from physical import adaptive,search
import json,random
import numpy as np

def induce(observe,seed=19090,budget=768,confirm=None):
    if budget<30:raise ValueError('At least 30 measurements needed')
    graph,tests,trace,log=learn(observe,seed,budget=budget,confirm=confirm)
    p=compile_graph(graph,tests)
    return p,dict(calls=len(log),actions=sum(map(len,log)),trace=trace)

class Library:
    """Use resettable five-command devices. Three executable slots by default."""
    def __init__(self,capacity=3):
        if capacity<1:raise ValueError('capacity must be positive')
        self.book=Store('value',capacity)
        self.time=0
    def encounter(self,observe,seed,full=False):
        r=random.Random(seed)
        probes=words(40,r,1,19)
        y=[label(observe(w)) for w in probes]
        key=self.book.select(probes,y,self.time)
        if key is None:
            p,info=induce(observe,confirm=None if full else 96)
        else:
            p=self.book.active[key]
            info=dict(calls=0,actions=0,trace=[])
        self.book.record(p,info['calls'],self.time)
        self.time+=1
        info.update(reused=key is not None,paid=info['calls']+len(y),total_actions=info['actions']+sum(map(len,probes)),
                    retained=p.address() in self.book.active)
        return Program(**p.export()),info
    def save(self):
        return json.dumps(dict(capacity=self.book.capacity,time=self.time,ledger=self.book.records,
                     programs={k:p.export() for k,p in self.book.active.items()}),allow_nan=False,sort_keys=True)
    @classmethod
    def restore(cls,data):
        d=json.loads(data);b=cls(d['capacity']);b.time=d['time']
        b.book.records=d['ledger']
        b.book.active={k:Program(**p) for k,p in d['programs'].items()}
        if len(b.book.active)>b.book.capacity:raise ValueError('capacity exceeded')
        for k,p in b.book.active.items():
            if k not in b.book.records or p.address()!=k:raise ValueError('corrupt program')
        return b

def displacement(primitive,dials):
    """Bridge to the stage 12 F(a,b) contract. No rescaling of an unknown instrument."""
    d=np.asarray(dials,float)
    if d.ndim<2 or d.shape[-1]!=2 or not np.isfinite(d).all() or abs(d).max()>1:
        raise ValueError('expected a final dimension of two calibrated inputs in [-1,1]')
    u=primitive(d[...,0],d[...,1])
    if not np.isfinite(u).all() or np.max(abs(u))>4:raise ValueError('needs a calibrated input in [-4,4] mm')
    return u

def fit_motion(X,y,V,dy):
    """Fit an end-only continuous device. Use 384 sequences plus 128 independent checks."""
    X,y,V,dy=[np.asarray(b,float) for b in (X,y,V,dy)]
    if any(not np.isfinite(a).all() for a in [X,y,V,dy]) or max(abs(X).max(),abs(V).max())>4:
        raise ValueError('Nonfinite sample or input outside the calibrated range')
    record=adaptive.choose(X,y,V,dy)
    return Motion(record['pool'][record['selected']]),record

class Motion:
    def __init__(self,definition):
        self.definition=definition
        self.reset()
    def reset(self):self.state=np.zeros(self.definition['order'])
    def step(self,x):
        if not np.isfinite(x) or abs(x)>4:raise ValueError('input outside calibration')
        d=self.definition
        if d['kind']=='static':return float(search.instant(d['static'],np.array([[x]]))[0])
        if d['kind']=='linear':
            z=x+self.state@d['feedback']
            self.state[1:]=self.state[:-1].copy();self.state[0]=z
            return float(self.state@d['readout'][:-1]+d['readout'][-1])
        p=d['tree']
        v=[(x/4.,self.state[0],0.)[j]+b for j,b in zip(p['terms'],p['bias'])]
        o=search.OPS
        self.state[0]=np.clip(o[p['ops'][1]](o[p['ops'][0]](*v[:2]),v[2]),-2,2)
        return float(p['gain']*self.state[0]+p['intercept'])
    def predict(self,X):return adaptive.predict(self.definition,np.asarray(X,float))

