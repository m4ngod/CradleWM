"""H. The single mixed bank receives no simulator identifier or prior assignment."""
from run15 import P,write,assess,Meter,SINGLES,target_func,label
from hidden15 import sealed
from mixed15 import setup
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,sys
import numpy as np
import exam_g
from cradle15 import learn, Memory, History
from extended15 import restore


def integrity():
    sealed("g")
    for name,v in json.loads((P/"unified.lock").read_text()).items():
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==v


def setup_h(g):
    origins,targets,_=setup(g+16)
    def centered(fun):
        zero=fun(np.empty((1,0,2)))
        return lambda x,*args:fun(x,*args)-zero
    def wrapped(f,flags):
        return target_func(centered(f),flags)
    records=[]
    for j,name,t,f in targets:
        records.append(("A" if j<4 else "E",j,name,t,f))
    for j,(name,fun) in enumerate(exam_g.make(g+16)):
        origins.append(wrapped(fun,SINGLES[0]))
        for flags in SINGLES:
            records.append(("G",j+8,name,label(flags),wrapped(fun,flags)))
    for j,(name,fun) in enumerate(exam_g.make(g+32)):
        records.append(("N",None,name,"new",wrapped(fun,SINGLES[0])))
    assert len(origins)==12 and len(records)==40
    return origins,records


def group(g):
    origins,targets=setup_h(g)
    order=np.random.default_rng([150088,g])
    def seed():
        return int(order.integers(0,2**62))
    roots={}
    rows,logs=[],[]
    memory=Memory()
    for i in order.permutation(12).tolist():
        n,r=seed(),seed()
        meter=Meter(origins[i],n,192)
        w,d=learn(meter,seed=r,budget=192)
        memory=memory.remember(d)
        assert meter.used==192
        roots[i]=dict(direct=restore(d["source"]["direct"]["export"]),
                      history=History.restore(d["source"]["history"]))
        logs.append(dict(index=[g,i,"source"],record=d))
    snapshot=memory.dumps()
    memory=Memory.loads(snapshot)
    assert memory.dumps()==snapshot and len(memory.history)==len(memory.direct.sources())==12
    for i in order.permutation(40).tolist():
        suite,j,name,t,cb=targets[i]
        n,r,b=seed(),seed(),seed()
        meter=Meter(cb,n,48)
        model,d,(prior,pd),cold,plain,direct=learn(meter,memory=memory,seed=r,details=True)
        assert meter.used==d["reads"]==48 and snapshot==memory.dumps()
        if suite in ("G","N"):
            assert not cb(np.empty((1,0,2))).any()
        col=None
        if t=="sensor":
            test=np.random.default_rng(b).uniform(-1.,1.,(32,8,2))
            diff=abs(cb(test)-origins[j](test)).max(axis=0)
            assert (diff>1.e-7).sum()==1
            col=int(diff.argmax())
        arms=dict(model=model,prior=prior,cold=cold,plain=plain)
        if t!="new":
            arms.update(frozen=roots[j][d["route"]],reference=roots[j][pd["route"]])
        score=assess(cb,[b],arms)
        def verdict(report,k,frozen):
            if t=="new":
                return int(report["diagnosis"]=="build"),0
            src=roots[j][report["route"]]
            correct=(report["before"]==src.keys() and report["diagnosis"]==t and
                     (col is None or report["choice"]=="sensor"+str(col)))
            if correct:
                assert report["changed"]==([] if t=="keep" else [t])
            valid=(correct and t!="keep" and score[k+"8"]<=min(.90*score[frozen+"8"],score[frozen+"8"]-.05))
            return int(correct),int(valid)
        ok,strict=verdict(d,"model","frozen")
        old,earlier=verdict(pd,"prior","reference")
        calls=d["choice"] in ("law-rebind","law-reuse")
        share=(suite=="E" and calls and roots[j]["direct"].law.op is not None
               and model.law.op.key==roots[j]["direct"].law.op.key)
        rows.append(dict(group=g,suite=suite,slot=j,device=name,truth=t,route=d["route"],order=d["order"],
             decision=d["diagnosis"],choice=d["choice"],right=ok,strict=strict,prior_right=old,
             prior_strict=earlier,prior_choice=pd["diagnosis"],called=int(calls),matched=int(share),
             **{k+str(h):score.get(k+str(h),"") for k in ("model","prior","plain","cold","frozen","reference") for h in (8,32)}))
        logs.append(dict(index=[g,j,t,suite,name],record=d,previous=pd))
    return rows,logs


def run(out,n):
    integrity()
    assert __debug__
    out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=n) as pool:
        groups=list(pool.map(group,range(16)))
    rows,logs=([r for group in groups for r in group[i]] for i in range(2))
    write(out/"scores.csv",rows)
    with (out/"programs.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for l in logs:
            f.write(json.dumps(l,allow_nan=False,separators=(",",":"))+"\n")
    change=[r for r in rows if r["truth"] not in ("keep","new")]
    new=[r for r in rows if r["truth"]=="new"]
    assert (len(rows),len(change),len(new))==(640,384,128)
    intervals=[]
    draws=np.random.default_rng(151008).integers(0,16,(20000,16))
    for data,k,ref in [(rows,"model8","cold8"),(rows,"model8","prior8"),
                       (change,"strict","prior_strict"),(new,"model8","prior8")]:
        delta=np.array([r[k]-r[ref] for r in data]).reshape(16,-1).mean(axis=1)
        lo,hi=np.quantile(delta[draws].mean(axis=1),[.025/4,1-.025/4])
        intervals.append(dict(n=len(data),metric=k,vs=ref,delta=delta.mean(),low=lo,high=hi))
    write(out/"primary.csv",intervals)
    summary=[]
    for tag,part in [("all",rows),("change",change),("new",new)]+[
        (t,[r for r in rows if r["truth"]==t]) for t in ("keep","law","state","sensor")]+[
        (k+"-"+t,[r for r in rows if r["suite"]==k and r["truth"]==t])
        for k in ("A","G","E","N") for t in (("new",) if k in ("E","N") else ("law","state","sensor","keep"))]:
        line=dict(split=tag,n=len(part),history=sum(r["route"]=="history" for r in part),
                  **{k:sum(r[k] for r in part) for k in ("right","strict","prior_right","prior_strict","called","matched")},
                  **{k+str(h):np.mean([r[k+str(h)] for r in part]) for k in
                     ("model","prior","cold","plain") for h in (8,32)})
        print(tag,line["right"],line["strict"],line["prior_strict"],
              *(round(line[k+"8"],4) for k in ("model","prior","cold")))
        summary.append(line)
    write(out/"means.csv",summary)
    integrity()


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else P/"results/h",int(sys.argv[2]) if len(sys.argv)>2 else 8)

