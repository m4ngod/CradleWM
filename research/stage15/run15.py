"""One evaluator. Task identities and scoring code never enter cwm15."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,itertools,json,sys,time
import numpy as np
from cwm15 import World,learn,fit,recall,combine,collect,SIGMA
from lock15 import check

P=Path(__file__).resolve().parent
PARTS=("law","state","sensor")
SINGLES=[(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
MULTI=[a for a in itertools.product((0,1),repeat=3) if sum(a)>=2]


class Meter:
    def __init__(self,sensor,seed,n):
        self.sensor=sensor
        self.noise=np.random.default_rng(seed).normal(0,SIGMA,(n,5))
        self.used=0
        self.words=[]

    def __call__(self,word):
        if self.used>=len(self.noise):
            raise RuntimeError("Budget exceeded")
        result=self.sensor(word[None])[0]+self.noise[self.used]
        self.words.append(word.copy())
        self.used+=1
        return result


def learn_one(sensor,seed,n,parent=None,active=True,library=()):
    meter=Meter(sensor,seed+[0],n)
    world,info,ctrl=learn(meter,seed=seed+[1],budget=n,parent=parent,active=active,
                          library=library,controls=True)
    assert meter.used==info["reads"]==n and info["actions"]==sum(map(len,meter.words))
    assert World.restore(info["export"]).keys()==world.keys()
    if parent:
        assert parent.keys()==info["before"]
    return world,info,ctrl


def assess(sensor,seed,models):
    out={}
    for h in (8,32):
        u=np.random.default_rng(seed+[3,h]).uniform(-1,1,(256,h,2))
        # No endpoint measurement or latent state is supplied during prediction.
        predictions={k:v.predict(u) for k,v in models.items()}
        truth=sensor(u)
        assert truth.shape==(256,5) and np.isfinite(truth).all()
        for name,pred in predictions.items():
            assert pred.shape==truth.shape and np.isfinite(pred).all()
            out[name+str(h)]=float(abs(pred-truth).mean())
    return out


def target_func(f,flags):
    return lambda u:f(u,*map(bool,flags))


def label(flags):
    return "+".join(k for k,b in zip(PARTS,flags) if b) or "keep"


def readings_tag(p,details):
    return dict(cause=details["diagnosis"],chosen=details["choice"],
                rank=len(p.state),queries=details["reads"],actions=details["actions"],
                redirected=details["redirected"])


def group_a(g):
    from exam_a import make
    rows,mix,logs=[],[],[]
    tasks=make(g)
    assert len(tasks)==4
    for j,(name,device) in enumerate(tasks):
        root=[150011,g,j]
        header=dict(group=g,slot=j,device=name)
        src=target_func(device,(0,0,0))
        parent,original,ctrl=learn_one(src,root+[0],192)
        frozen=parent.export()
        logs.append(dict(index=[g,j,"source"],fit=original))
        outcomes={}
        # The same random stream is used for all single changes within a device.
        for flags in SINGLES:
            current=target_func(device,flags)
            seed=root+[1]
            w,info,alts=learn_one(current,seed,48,parent)
            fixed,extra,_=learn_one(current,seed,48,parent,False)
            assert parent.export()==frozen and not extra["redirected"]
            outcomes[flags]=(w,info)
            logs.append(dict(index=[g,j,label(flags)],fit=info,fixed=extra))
            change=label(flags)
            scores=assess(current,seed,dict(model=w,fixed=fixed,**alts))
            true_row=-1
            if flags[-1]:
                sentinel=np.random.default_rng(root+[17]).uniform(-1,1,(40,8,2))
                which=np.max(abs(src(sentinel)-current(sentinel)),axis=0)>1e-7
                assert which.sum()==1
                true_row=int(np.argmax(which))
            right=(change==info["diagnosis"] and
                   (not flags[-1] or info["choice"]=="sensor"+str(true_row)))
            if right:
                assert sorted(info["changed"])==([] if change=="keep" else [change])
            eligible=right and change!="keep" and scores["model8"]<=min(
                scores["frozen8"]*.9,scores["frozen8"]-.05)
            rows.append(dict(**header,truth=change,true_channel=true_row,**readings_tag(w,info),
                        right=int(right),strict=int(eligible),**scores))
        perm=np.random.default_rng(root+[8]).permutation(4)
        training=[outcomes[SINGLES[i]] for i in perm]
        whole=[parent]+[p for p,_ in training]
        bank=combine(parent,training)
        # Reference: use known scenario membership, but no simulator parameters.
        for flags in SINGLES+MULTI:
            measure=target_func(device,flags)
            seed=root+[9]
            a=Meter(measure,seed+[0],6)
            b=Meter(measure,seed+[0],6)
            selected=recall(a,bank,seed+[1])
            single=recall(b,whole,seed+[1])
            assert a.used==b.used==6 and all(np.array_equal(x,y) for x,y in zip(a.words,b.words))
            guided=World(*(getattr(outcomes[SINGLES[i+1]][0] if flags[i] else parent,part)
                           for i,part in enumerate(PARTS)))
            scores=assess(measure,seed,dict(model=selected,whole=single,frozen=parent,guided=guided))
            changed=[p for p in PARTS if selected.keys()[p]!=parent.keys()[p]]
            for k in PARTS:
                assert any(selected.keys()[k]==item.keys()[k] for item in whole)
            mix.append(dict(**header,truth=label(flags),n=sum(flags),library=len(bank),
                            choice="+".join(changed) or "keep",novel=int(len(changed)>1),
                            correct_set=int(label(flags)==("+".join(changed) or "keep")),
                            **scores))
        assert parent.export()==frozen
    return rows,mix,logs


def group_b(g):
    from exam_b import make
    tasks=make(g)
    assert len(tasks)==4
    donors=[]
    logs=[]
    rows=[]
    for j,(name,source,target) in enumerate(tasks):
        m,log,alt=learn_one(source,[150022,g,j,0],192)
        donors.append((m.law.op,) if log["promote"] else ())
        logs.append(dict(index=[g,j,"source"],fit=log))
    for j,(name,source,target) in enumerate(tasks):
        seed=[150022,g,j,1]
        my=donors[j]
        other=donors[(j+1)%4]
        # Once measured, identical labels and histories serve all competitors.
        meter=Meter(target,seed+[0],48)
        data,audit=collect(meter,seed+[1],48)
        assert meter.used==48
        w,info,alts=fit(data,library=my,controls=True)
        info.update(audit)
        wrong,wrong_log=fit(data,library=other)
        local=alts["local"]
        simple=alts["base"]
        reuse=info["choice"]=="law-reuse"
        if reuse:
            assert my and w.law.op.key==my[0].key
        else:
            assert w.keys()==local.keys()
        logs.append(dict(index=[g,j,"target"],fit=info,wrong=wrong_log))
        score=assess(target,seed,dict(model=w,local=local,base=simple,wrong=wrong))
        ref=min(score[k+"8"] for k in ("local","base","wrong"))
        rows.append(dict(group=g,slot=j,device=name,promoted=int(bool(my)),
                     mismatch_available=int(bool(other)),reused=int(reuse),
                     strict=int(reuse and score["model8"]<=min(ref*.9,ref-.05)),
                     key=my[0].key if my else "",**readings_tag(w,info),**score))
    return rows,[],logs


def write(path,data):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def run(kind,path,n):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    path=Path(path)
    path.mkdir(exist_ok=False,parents=True)
    locks={"learner":check(),"exam":check(kind)}
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=list(pool.map(group_a if kind=="a" else group_b,range(16)))
    assert locks=={"learner":check(),"exam":check(kind)}
    data,mix,logs=([row for group in records for row in group[i]] for i in range(3))
    write(path/"scores.csv",data)
    if mix:
        write(path/"combined.csv",mix)
    with (path/"programs.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for log in logs:
            f.write(json.dumps(log,allow_nan=False,separators=(",",":"))+"\n")
    (path/"inputs.json").write_text(json.dumps(locks,indent=2),encoding="utf8")
    print(kind,len(data),len(mix),len(logs),round(time.perf_counter()-started,1))


if __name__=="__main__":
    kind=sys.argv[1]
    assert kind in ("a","b")
    run(kind,sys.argv[2] if len(sys.argv)>2 else P/"results"/kind,
        int(sys.argv[3]) if len(sys.argv)>3 else 8)

