"""Frozen selection rule for black-box, resettable instruments.
The two identities in src are always (temporal response, command features).
"""
from align20 import *
from dataclasses import field

@dataclass
class Choice:
    name:str
    src:tuple
    model:object
    risk:float
    def meta(self):
        return dict(name=self.name,src=self.src,risk=float(self.risk))
    def rollout(self,u):
        return self.model.rollout(u)

def risk(e):
    return float(.58*e.mean()+.42*e[:,-1].mean())

def interface(x,z,zero,f,h,folds):
    # Stack design only once. The held out readouts never enter a fold fit.
    B=design(x,f,h).reshape(len(z),40,-1)
    v=z.reshape(len(z),40)
    def est(take):
        A=B[take].reshape(-1,B.shape[-1])
        return solve(A,v[take].ravel(),.009)
    err=np.empty_like(z)
    for tr,va in folds:
        err[va]=(B[va]@est(tr)-v[va]).reshape(-1,8,5)
    mat=est(slice(None)).reshape(f.shape[1],len(h))
    return Bridge(f,h,mat,zero),risk(abs(err))

def fit_to_drive(u,y,sensor,f,folds):
    # Single source: keep its command projection and relearn all dynamics.
    def make(ix):
        data=batch(u[ix],y[ix],sensor,1)
        return train(data,1,.24,9,sensor,drive=f)
    err=np.empty_like(y)
    for tr,va in folds:err[va]=make(tr).rollout(u[va])-y[va]
    return make(slice(None)),risk(abs(err))

def coupling(a,drive,obs,folds,u,y):
    def make(ix):
        return wire(a,drive,tuple(q[ix].reshape((-1,)+q.shape[2:]) for q in obs))
    err=np.empty_like(y)
    for tr,va in folds:err[va]=make(tr).rollout(u[va])-y[va]
    return make(slice(None)),risk(abs(err))

def competition(entries):
    return min(entries,key=lambda v:v.risk)

def choose(single,allowed):
    # Reserve a margin for searching over source pairs.
    w=competition(single)
    if not allowed:return w
    z=competition(allowed)
    return z if z.risk < .96*w.risk-.002 else w

class CradleWM:
    def __init__(self):
        self.legacy=old.Agent()
        self.bank=[]
    def learn(self,r,u,y):
        r,u,y=map(np.asarray,(r,u,y))
        assert u.shape==(len(u),8,2) and len(u)>=3 and y.shape==(len(u),8,5) and r.shape==(4,5)
        k=self.legacy.clock
        saved=self.bank
        self.inputs=[a.fingerprint() for a in saved]
        case=old.Case(r,u,y)
        # The rolling Stage 19 state proposes its own prediction. Its five-slot
        # history is the same irrespective of which outer candidate is selected.
        w,opts,_=self.legacy.update(case)
        self.legacy=old.Agent.restore(encode(self.legacy.record()))
        def convert(q,name):
            return Choice(name,tuple(q.src),q.m,float(q.score))
        origin=convert(w,'stage19')
        cold=convert(old.select(case.new+case.novel),'cold')
        keep=convert(old.select([q for q in opts if q.action in old.LOCAL+('keep',)]),'either')
        one=convert(old.select([q for q in opts if q.action not in old.COMPOSE]),'legacy_single')
        single=[one,cold,keep]
        if w.action not in old.COMPOSE:single.insert(0,origin)
        raw=[]; aligned=[]; wires=[]
        folds=case.folds[:-1]
        zero=r.mean(0)
        x=lag(phi(u),8).reshape(-1,8,9)
        for a in saved:
            i=a.id
            ob=batch(u,y,a.carrier.sensor,2)
            ob=tuple(t.reshape((len(u),8)+t.shape[1:]) for t in ob)
            for name,f in [('linear',np.eye(9)[:,:2]),('full',np.eye(9)),('self',a.f)]:
                single.append(Choice(name,(i,),*interface(x,y-zero,zero,f,a.h,folds)))
            single.append(Choice('drive_only',(i,),*fit_to_drive(u,y,case.sensor,a.f,folds)))
            single.append(Choice('generic_wire',(i,),*coupling(a.carrier,replace(a.carrier,drive=np.eye(9)),ob,folds,u,y)))
            for b in saved:
                if b.id==i:continue
                pair=(i,b.id)
                m=replace(a.carrier,drive=b.carrier.drive,link=b.carrier.link)
                raw.append(Choice('raw',pair,m,risk(abs(m.rollout(u)-y))))
                aligned.append(Choice('bridge',pair,*interface(x,y-zero,zero,b.f,a.h,folds)))
                wires.append(Choice('wire',pair,*coupling(a.carrier,b.carrier,ob,folds,u,y)))
        self.single=single
        self.pairs=aligned+wires+raw
        self.ctrl=dict(stage19=origin,cold=cold,either=keep,single=competition(single),
                       direct=choose(single,raw),rewire=choose(single,raw+wires),
                       narrow=choose(single,aligned))
        self.pick=choose(single,self.pairs)
        self.mode=w.action
        self.reject={}
        for i in (self.pick.src if self.pick.name in ('wire','bridge','raw') else ()):
            # Re-select without this source in either slot of any new pairing.
            # All single-source options remain, including this source.
            self.reject[i]=choose(single,[v for v in self.pairs if i not in v.src])
        assert self.inputs==[a.fingerprint() for a in saved]
        self.previous=saved
        self.bank=(saved+[extract(k,u,y,r,case.carrier.base)])[-8:]
        return self.pick

