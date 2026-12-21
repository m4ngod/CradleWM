"""Factorized, open-loop CradleWM, with no imports from any evaluator."""
from dataclasses import dataclass, asdict, replace
import itertools, json
import numpy as np
from language15 import Law, Primitive, digest, discover, fixed_candidates, call_library

SIGMA=.06


def tup(a):
    return tuple(map(tuple,a.tolist())) if a.ndim==2 else tuple(a.tolist())


@dataclass(frozen=True)
class Reader:
    matrix: tuple
    offset: tuple

    def __call__(self,z):
        return z@np.asarray(self.matrix)+self.offset

    def inverse(self,y,omit=None):
        mask=np.arange(5)!=omit if omit is not None else np.ones(5,bool)
        return (np.asarray(y)-self.offset)[...,mask] @ np.linalg.pinv(np.asarray(self.matrix)[:,mask])

    def redundancy(self):
        a=np.asarray(self.matrix)
        return min(np.linalg.svd(np.delete(a,i,axis=1),compute_uv=False)[-1]
                   for i in range(a.shape[1]))/max(np.linalg.norm(a,2),1e-8)


@dataclass(frozen=True)
class World:
    law: Law
    state: tuple
    sensor: Reader

    def predict(self,words):
        """Predict a batch of equally long open-loop action sequences, without measurements."""
        a=np.asarray(words,float)
        if a.ndim!=3 or a.shape[2]!=2 or not np.isfinite(a).all() or np.max(abs(a),initial=0)>1.00000001:
            raise ValueError("Expected a batch of T by 2 histories in [-1,1]")
        z=np.broadcast_to(self.state,(len(a),len(self.state)))
        for u in a.transpose(1,0,2):
            z=self.law(z,u)
        return self.sensor(z)

    def keys(self):
        return dict(law=self.law.key,state=digest(self.state),sensor=digest(asdict(self.sensor)))

    def export(self):
        return json.loads(json.dumps(asdict(self),allow_nan=False))

    @staticmethod
    def restore(obj):
        l,s=obj["law"],obj["sensor"]
        op=Primitive(tuple(l["op"]["values"])) if l["op"] is not None else None
        return World(Law(l["basis"],tuple(map(tuple,l["weights"])),op,tuple(l["direction"])),
                     tuple(obj["state"]),Reader(tuple(map(tuple,s["matrix"])),tuple(s["offset"])))


def batch(world,seq):
    by_length={}
    out=np.empty((len(seq),5))
    for i,w in enumerate(seq):
        by_length.setdefault(len(w),[]).append(i)
    for indices in by_length.values():
        out[indices]=world.predict(np.array([seq[i] for i in indices]))
    return out


def readout(y):
    center=y.mean(0)
    _,s,v=np.linalg.svd(y-center,full_matrices=False)
    rank=int(np.clip(np.sum(s>2.25*SIGMA*np.sqrt(len(y))),1,3))
    return Reader(tup(v[:rank]),tup(center))


def remeasure(sensor,ys,j):
    z=sensor.inverse(ys,j)
    a=np.column_stack((z,np.ones(len(z))))
    c=np.linalg.lstsq(a,ys[:,j],rcond=1.e-7)[0]
    w=np.array(sensor.matrix)
    b=np.array(sensor.offset)
    w[:,j]=c[:-1]
    b[j]=c[-1]
    return Reader(tup(w),tup(b))


@dataclass
class Sample:
    reset: np.ndarray
    before: np.ndarray
    u: np.ndarray
    after: np.ndarray
    check: list
    readings: np.ndarray
    directed: int=0

    def ys(self):
        return np.vstack((self.reset,self.before,self.after))


def propose(data,parent=None,library=(),grow=True):
    """One search in a common coordinate system. Parent and library are optional."""
    ys=data.ys()
    sensor=parent.sensor if parent else readout(ys)
    state=parent.state if parent else tup(sensor.inverse(data.reset.mean(0)))
    z=sensor.inverse(data.before)
    y=sensor.inverse(data.after)
    fixed=fixed_candidates(z,data.u,y)
    proposals={}
    # Separate the content of an initial state from the transition that updates it.
    if parent:
        proposals["keep"]=parent
        proposals["state"]=replace(parent,state=tup(sensor.inverse(data.reset.mean(0))))
        for j in range(5):
            proposals["sensor"+str(j)]=replace(parent,sensor=remeasure(sensor,ys,j))
    for _,law in fixed:
        proposals["law-"+law.basis]=World(law,state,sensor)
    if grow:
        op=discover(z,data.u,y)
        if op is not None:
            proposals["law-new"]=World(op,state,sensor)
    known=list(library)
    if parent and parent.law.op is not None:
        known.append(parent.law.op)
    if known:
        reused=call_library(z,data.u,y,known)
        if reused is not None:
            proposals["law-reuse"]=World(reused,state,sensor)
    return proposals


def collect(observe,seed,n,parent=None,active=True):
    """n counts complete five-sensor reads, including all resets and validations."""
    if n<40 or n%2:
        raise ValueError("Use an even budget of at least 40 reads")
    rng=np.random.default_rng(seed)
    calls=[]
    def ask(w):
        if len(calls)>=n:
            raise RuntimeError("Overspent")
        calls.append(w.copy())
        v=np.array(observe(w.copy()),dtype=float,copy=True)
        if v.shape!=(5,) or not np.all(np.isfinite(v)):
            raise ValueError("Need five noisy endpoint readings")
        return v
    validation=20 if n>=100 else 12
    m=(n-4-validation)//2
    seq=[rng.uniform(-1,1,(int(rng.integers(1,9)),2)) for _ in range(m+42)]
    checks=[rng.uniform(-1,1,(k,2)) for k in ([1,2,3,4,6,8]*4)[:validation]]
    res=np.array([ask(np.empty((0,2))) for _ in range(4)])
    x,u,y=[],[],[]
    def add(w):
        x.append(ask(w))
        u.append(rng.uniform(-1,1,2))
        y.append(ask(np.vstack((w,u[-1]))))
    def interim():
        return Sample(res,np.array(x),np.array(u),np.array(y),[],np.empty((0,5)))
    k=m-min(6,m//2)
    for w in seq[:k]:
        add(w)
    ids=list(range(m-k))
    if active and parent:
        initial=propose(interim(),parent,grow=False)
        candidates=seq[k:]
        multi=np.stack([batch(p,candidates) for p in initial.values()])
        gap=multi.std(0).mean(1)
        if gap.mean()>SIGMA:
            ids=list(np.argsort(-gap,kind="stable")[:m-k])
    for i in ids:
        add(seq[k+i])
    data=interim()
    data.directed=sum(int(i>=m-k) for i in ids)
    data.check=checks
    data.readings=np.array([ask(w) for w in checks])
    assert len(calls)==n
    return data,dict(reads=n,scalars=n*5,actions=sum(map(len,calls)),
                     queries=digest([w.tolist() for w in calls]),redirected=data.directed)


def category(k):
    return k.rstrip("01234").split("-")[0]


def score(world,data):
    # The endpoint validation, reset consistency, and redundant-sensor residual
    # all use paid observations. No latent simulator coordinates are supplied.
    val=np.abs(batch(world,data.check)-data.readings).mean()
    start=np.abs(world.sensor(np.array(world.state))-data.reset.mean(0)).mean()
    data_y=data.ys()
    cross=np.abs(world.sensor(world.sensor.inverse(data_y))-data_y).mean()
    return float(val+.65*start+.50*cross)


def select(proposals,loss,parent=None,allow=lambda _:True):
    keys=[k for k in proposals if allow(k)]
    def cost(k):
        # A stable forecast is cheap. A stored edit competes at the same price
        # as a newly inferred one. The IC for growing the dictionary is explicit.
        price=.012 if k in ("law-new","law-reuse") else 0.
        if parent:
            price+= {"keep":0.,"state":.015,"sensor":.015,"law":.025}[category(k)]
        return loss[k]+price
    k=min(keys,key=cost)
    return k,proposals[k]


def fit(data,parent=None,library=(),controls=False):
    candidates=propose(data,parent,library)
    losses={k:score(p,data) for k,p in candidates.items()}
    def choose(allow=lambda _:True):
        return select(candidates,losses,parent,allow)
    key,world=choose()
    cause=category(key)
    if parent is not None and parent.sensor.redundancy()<.18:
        cause="undecided"
    before=parent.keys() if parent else {}
    changed=sorted(k for k,v in world.keys().items() if before.get(k)!=v)
    if parent:
        assert changed==([] if key=="keep" else [category(key)])
    report=dict(choice=key,diagnosis=cause,changed=changed,losses=losses,
                before=before,after=world.keys(),rank=len(world.state),
                redundant=float(world.sensor.redundancy()),export=world.export())
    # A learned operation is inserted only when its validation score is below
    # the best unexpanded alternative by an absolute and a relative margin.
    simple,unchanged=choose(lambda k:k not in ("law-new","law-reuse"))
    admitted=(key=="law-new" and losses[key]<.90*losses[simple]
              and losses[simple]-losses[key]>.025)
    report["promote"]=bool(admitted)
    if not controls:
        return world,report
    alternatives=dict(base=unchanged,local=choose(lambda k:k!="law-reuse")[1])
    if parent:
        for tag in ("state","law","sensor"):
            alternatives[tag]=choose(lambda k:category(k) in ("keep",tag))[1]
        alternatives["frozen"]=parent
        alternatives["cold"]=fit(data)[0]
    return world,report,alternatives


def learn(observe,*,seed=15,budget=48,parent=None,library=(),active=True,controls=False):
    """The only required input is a function from actions to five terminal readings."""
    d,log=collect(observe,seed,budget,parent,active)
    result=fit(d,parent,library,controls)
    result[1].update(log)
    return result


def combine(parent,encounters):
    """No scenario IDs. Choose the largest reviewed improvement for each part."""
    best={}
    for candidate,info in encounters:
        tag=info["diagnosis"]
        if tag in ("keep","undecided"):
            continue
        if info["before"]!=parent.keys() or candidate.keys()!=info["after"]:
            raise ValueError("Incompatible or modified source")
        gain=info["losses"]["keep"]-info["losses"][info["choice"]]
        if tag not in best or gain>best[tag][0]:
            best[tag]=(gain,getattr(candidate,tag))
    names=sorted(best)
    return [replace(parent,**{k:best[k][1] for k in subset})
            for n in range(len(names)+1) for subset in itertools.combinations(names,n)]


def recall(observe,models,seed=15,budget=6):
    """Select a whole world from previous devices or from recombined parts."""
    rng=np.random.default_rng(seed)
    words=[rng.uniform(-1.,1.,(k,2)) for k in (0,1,2,4,6,8)]
    if budget!=len(words):
        raise ValueError("The recall protocol uses six probes")
    obs=np.array([observe(x.copy()) for x in words])
    if obs.shape!=(budget,5) or not np.isfinite(obs).all():
        raise ValueError("Expected finite sensor vectors")
    return min(models,key=lambda p:float(abs(batch(p,words)-obs).mean()))

