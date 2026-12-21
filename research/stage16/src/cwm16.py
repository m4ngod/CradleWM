"""Continual learner. Depends on measured traces only. No simulator imports."""
import numpy as np
from dataclasses import replace,dataclass
from itertools import combinations,product
import json
from cwm15 import Sample,World,batch,remeasure
from delay15 import History,hankel,infer_initial
import delay15
import extended15 as ext
from unified15 import distance,key
from express16 import Response,Factors,identify,fit_pair,induction,depth
from language15 import digest


def make_data(reset,u,y):
    # Disjoint complete validation trajectories.
    n=len(u)-3
    before=np.concatenate((np.tile(reset.mean(0),(n,1,1)),y[:n,:-1]),axis=1)
    train=[z[:t].copy() for z in u[:n] for t in range(1,9)]
    held=[z[:t].copy() for z in u[n:] for t in range(1,9)]
    return Sample(reset,before.reshape(-1,5),u[:n].reshape(-1,2),
                  y[:n].reshape(-1,5),held,y[n:].reshape(-1,5)),train


def history_fits(d,words,parent=None):
    y=np.vstack((d.reset,d.after))
    seq=[np.empty((0,2)) for _ in d.reset]+words
    b=parent.sensor if parent is not None else None
    if not b:
        _,_,v=np.linalg.svd(y-d.reset.mean(0),full_matrices=False)
        b=ext.Reader(ext.tup(v[:1]),ext.tup(d.reset.mean(0)))
    start=(0.,)*4 if parent is None else parent.state
    for law in hankel(seq,b.inverse(y)):
        h=History(law,start,b)
        yield h
        if parent is None:
            yield infer_initial(h,seq,y)


def state_edit(d,words,w):
    if isinstance(w,History):
        return infer_initial(w,[np.empty((0,2)) for _ in d.reset]+words,np.vstack((d.reset,d.after)))
    return replace(w,state=ext.tup(w.sensor.inverse(d.reset.mean(0))))


def score(w,d):
    z=abs(batch(w,d.check)-d.readings).reshape(-1,8,5)
    return float(.68*z.mean()+.32*z[:,-1].mean())


def tag(w):
    return "history" if isinstance(w,History) else "direct" if isinstance(w,World) else w.kind


def pack(w):
    return dict(family=tag(w),parameters=w.export())


def restore(item):
    k=item["family"]
    return (History.restore if k=="history" else ext.restore if k=="direct" else Response.restore)(item["parameters"])


@dataclass
class Proposal:
    w:object
    action:str
    cost:float
    parents:tuple=()
    row:int=-1
    fresh:bool=False
    error:float=0.
    def log(self):
        return dict(action=self.action,parents=self.parents,row=self.row,loss=self.error,
                    family=tag(self.w),keys=self.w.keys(),charge=self.cost)


def select(records):
    return min(records,key=lambda r:r.error+r.cost)


class Agent:
    def __init__(self,edit=True):
        self.edit=edit
        self.whole=[]     # complete candidate predictors and their provenance
        self.roots=[]     # unmodified candidate models fitted to each previous encounter
        self.factors=[]   # lag subspaces and action subspaces
        self.edits={}     # approved single-part edits by unmodified parent
        self.library={}   # validated operations
        self.epoch=0
        self.seen=set()

    def snapshot(self):
        return dict(whole=[(i,pack(w)) for i,w in self.whole],roots=[(i,pack(w)) for i,w in self.roots],
                edits={k:{p:(i,pack(w)) for p,(i,w) in v.items()} for k,v in self.edits.items()},
                library=[pack(w) for w in self.library.values()],
                factors=[(f.time.tolist(),f.drive.tolist()) for f in self.factors],epoch=self.epoch,edit=self.edit,seen=sorted(self.seen))

    @classmethod
    def load(cls,payload):
        d=json.loads(payload)
        o=cls(d["edit"])
        for k in ("roots","whole"):
            setattr(o,k,[(i,restore(w)) for i,w in d[k]])
        o.edits={k:{p:(i,restore(w)) for p,(i,w) in v.items()} for k,v in d["edits"].items()}
        for row in d["library"]:
            w=restore(row)
            o.library[w.law.op.key]=w
        o.factors=[Factors(np.asarray(t),np.asarray(a)) for t,a in d["factors"]]
        o.epoch=d["epoch"]
        o.seen=set(d["seen"])
        assert digest(o.snapshot())==digest(d)
        return o

    def plans(self,reset,u,y,candidates):
        """Choose three fresh trajectories using the first six complete trials."""
        d,_=make_data(reset,u,y)
        fit=ext.adapt(d)[0]
        committee=[fit]
        if self.whole:
            ranked=sorted(self.whole,key=lambda t:score(t[1],d))
            committee.extend(w for _,w in ranked[:3])
        else:
            committee.append(next(history_fits(d,[z[:t] for z in u[:3] for t in range(1,9)])))
        pred=np.stack([m.predict(candidates) for m in committee])
        uncertainty=pred.std(0).mean(-1)
        return np.argsort(-uncertainty,kind="stable")[:3].tolist()

    def update(self,reset,u,y):
        assert reset.shape==(4,5) and u.shape==(12,8,2) and y.shape==(12,8,5)
        d,words=make_data(reset,u,y)
        fresh,info=ext.adapt(d)
        history=min(history_fits(d,words),key=lambda w:score(w,d))
        fac=identify(u[:9],y[:9])
        proposals=[]
        def add(w,action,cost,parents=(),row=-1,fresh=False):
            q=Proposal(w,action,cost,tuple(parents),int(row),fresh,score(w,d))
            proposals.append(q)
            return q
        for w in (fresh,history,fit_pair(fac,u[:9],y[:9])):
            add(w,"build",.048,fresh=True)
        for i,w in self.whole:
            add(w,"keep",0,(i,))
        if self.edit:
            ops=[v.law.op for v in self.library.values()]
            if ops:
                alt,record=ext.adapt(d,library=ops)
                if record["choice"] in ("law-rebind","law-reuse"):
                    add(alt,"operation",.032)
            for i,w in self.roots:
                base=key(w)
                add(state_edit(d,words,w),"state",.016,(i,))
                for j in range(5):
                    add(replace(w,sensor=remeasure(w.sensor,d.ys(),j)),"sensor",.017,(i,),j)
                if isinstance(w,History):
                    alt=min(history_fits(d,words,w),key=lambda z:score(z,d))
                    add(alt,"law",.021,(i,))
                elif distance(w,d.ys())<.32:
                    alt,report=ext.adapt(d,w,ops)
                    if report["diagnosis"]=="law":add(alt,"law",.021,(i,))
                changes=self.edits.get(base,{})
                for n in (2,3):
                    for sub in combinations(sorted(changes),n):
                        models={p:getattr(changes[p][1],p) for p in sub}
                        parent=[i]+[changes[p][0] for p in sub]
                        add(replace(w,**models),"combine",.008,parent)
            # Reuse exact learned response subspaces, fitting only a local output map.
            for i,j in product(range(len(self.factors)),repeat=2):
                f=Factors(self.factors[i].time,self.factors[j].drive)
                add(fit_pair(f,u[:9],y[:9]),"paired" if i==j else "cross",.044,(i,j))
        ordinary=list(proposals)
        fresh_set=[q for q in proposals if q.fresh]
        intact=[q for q in proposals if q.action=="keep"]
        enabled=min(r.error for r in fresh_set)>.10
        total=0
        programs=[]
        if enabled:
            programs,total=induction(u[:9],y[:9])
            for p in programs:
                novel=any(depth(e)>1 for e in p.expressions)
                add(p,"invent" if novel else "shallow",.054,fresh=True)
        winner=select(proposals)
        scratch=select([p for p in proposals if p.fresh])
        # Additional exact-bank ablations. Same validation data; no writes of their own.
        alternatives=dict(whole=select(intact) if intact else scratch,
                          cold=scratch,whole_or_cold=select(intact+[scratch]),
                          fixed=select(ordinary),no_pair=select([p for p in proposals if p.action!="cross"]),
                          no_assembly=select([p for p in proposals if p.action!="combine"]))
        keep_old=self.snapshot()
        stored_before=digest(keep_old)
        new_nodes=[]
        if winner.action=="invent":
            new_nodes=[e for e in winner.w.expressions if depth(e)>1 and digest(e) not in self.seen]
        for p in programs:
            self.seen.update(digest(e) for e in p.expressions)
        parts={}
        if winner.action=="combine":
            parent=next(w for i,w in self.roots if i==winner.parents[0] and tag(w)==tag(winner.w))
            for field in sorted(self.edits[key(parent)]):
                if parent.keys()[field]!=winner.w.keys()[field]:
                    idx,prior=self.edits[key(parent)][field]
                    assert prior.keys()[field]==winner.w.keys()[field]
                    parts[field]=idx
        if winner.action in ("law","state","sensor"):
            parent=next(w for i,w in self.roots if i==winner.parents[0] and tag(w)==tag(winner.w))
            k=key(parent)
            dif=[field for field,ident in parent.keys().items() if ident!=winner.w.keys()[field]]
            assert dif==[winner.action]
            self.edits.setdefault(k,{})[winner.action]=(self.epoch,winner.w)
        # Preserve original predictors without mutation. All arms can retrieve all complete records.
        for w in (fresh,history):
            self.roots.append((self.epoch,w))
        oldkeys={key(w) for i,w in self.whole}
        for w in (fresh,history,scratch.w,winner.w):
            if key(w) not in oldkeys:
                self.whole.append((self.epoch,w))
                oldkeys.add(key(w))
        if info["promote"]:
            self.library[fresh.law.op.key]=fresh
        self.factors.append(fac)
        self.epoch+=1
        report=dict(selected=winner.log(),trials=len(proposals),generated=total,
                    prior_count=len(keep_old["whole"]),stored=len(self.whole),pre=stored_before,
                    post=digest(self.snapshot()),proposal=pack(winner.w),
                    controls={k:q.log() for k,q in alternatives.items()},
                    direct=fresh.keys(),history=history.keys(),factors=fac.keys(),
                    parts=parts,new_nodes=new_nodes,enumerated=[p.log() for p in ordinary])
        if winner.action=="cross":
            i,j=winner.parents
            assert np.array_equal(winner.w.time,self.factors[i].time)
            assert np.array_equal(winner.w.drive,self.factors[j].drive)
        return winner.w,report,{k:q.w for k,q in alternatives.items()},ordinary

