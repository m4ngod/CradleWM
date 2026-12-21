"""Mixed-case benchmark F. Ground truth is confined to this evaluator."""
from follow15 import locks
from run15 import Meter,P,SINGLES,MULTI,label,write,assess,PARTS
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,hashlib,json
import numpy as np
import exam_a as a
import exam_e as e
import extended15 as ext
from unified15 import learn, Store, key


def check():
    locks("e")
    for name,sha in json.loads((P/"mixed.lock").read_text()).items():
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==sha


def setup(g):
    empty=np.zeros((1,0,2))
    def calibrate(f):
        offset=f(empty,sensor=True)-f(empty)
        def read(flags):
            return lambda x:f(x,*map(bool,flags))-offset*flags[-1]
        return read
    devices=[(name,calibrate(a._device(fn,np.random.default_rng([23511,g+32,i]))))
             for i,(name,fn) in enumerate(zip(("Spin","Diode","Shuttle","Adsorption"),
                (a._spin,a._diode,a._shuttle,a._surface)))]
    rng=np.random.default_rng([15105,g+32])
    other=[build(rng) for build in (e._foil,e._heater,e._linkage,e._snap)]
    origins=[f(SINGLES[0]) for name,f in devices]+[s for name,s,d in other]
    targets=[(j,n,label(flags),f(flags)) for j,(n,f) in enumerate(devices) for flags in SINGLES]
    targets.extend((4+j,n,"new",d) for j,(n,s,d) in enumerate(other))
    return origins,targets,devices


def group(g):
    origins,targets,devices=setup(g)
    rows,combo,logs=[],[],[]
    base=[150066,g]
    order=np.random.default_rng(base+[0])
    bank=Store()
    source={}
    for j in order.permutation(len(origins)).tolist():
        seed=base+[1,j]
        w,d=learn(Meter(origins[j],seed+[0],192),budget=192,seed=seed+[1])
        bank=bank.add(w,d)
        source[j]=(w,d)
        logs.append(dict(index=[g,j,"source"],record=d))
    assert len(bank.sources())==8
    updates=[]
    for k in order.permutation(len(targets)).tolist():
        j,name,truth,cb=targets[k]
        seed=base+[2,k]
        m=Meter(cb,seed+[0],48)
        w,d,data=learn(m,bank=bank,seed=seed+[1],return_data=True)
        assert m.used==d["reads"]==48
        cold=ext.adapt(data)[0]
        origin,old=source[j]
        scores=assess(cb,seed,dict(model=w,cold=cold,frozen=origin))
        same=d["before"]==origin.keys()
        found=d["nearest"]==key(origin)
        if truth=="new":
            correct=d["mode"]=="build"
        else:
            correct=same and d["diagnosis"]==truth
            if truth=="sensor":
                test=np.random.default_rng(seed+[8]).uniform(-1.,1.,(16,8,2))
                col=abs(cb(test)-origins[j](test)).max(axis=0).argmax()
                correct=correct and d["choice"]=="sensor"+str(col)
            if correct:
                assert d["changed"]==([] if truth=="keep" else [truth])
        strict=(truth not in ("keep","new") and correct
                and scores["model8"]<=min(.90*scores["frozen8"],scores["frozen8"]-.05))
        reuse=d["choice"] in ("law-reuse","law-rebind")
        matched=reuse and old["promote"] and w.law.op.key==origin.law.op.key
        updates.append((w,d))
        rows.append(dict(group=g,device=name,truth=truth,nearest=int(found),mode=d["mode"],
                  decision=d["diagnosis"],choice=d["choice"],right=int(correct),strict=int(strict),
                  reuse=int(reuse),matched=int(matched),**scores))
        logs.append(dict(index=[g,j,truth],record=d))
    for k in order.permutation(len(updates)):
        bank=bank.add(*updates[k])
    snapshot=bank.dumps()
    restarted=Store.loads(snapshot)
    assert restarted.dumps()==snapshot
    whole=restarted.worlds(False)
    all_parts=[w.keys() for w in whole]
    for j,(name,build) in enumerate(devices):
        for i,flags in enumerate(MULTI):
            seed=base+[3,j,i]
            cb=build(flags)
            left,right=(Meter(cb,seed+[0],6) for _ in range(2))
            w,review=learn(left,bank=restarted,budget=6,seed=seed+[1])
            rival=ext.recall(right,whole,seed=seed+[1])
            assert left.used==right.used==6 and all(np.array_equal(x,y) for x,y in zip(left.words,right.words))
            tags=w.keys()
            assert all(any(p[k]==tags[k] for p in all_parts) for k in PARTS)
            truth=label(flags)
            chosen="+".join(k for k in PARTS if tags[k]!=source[j][0].keys()[k])
            scores=assess(cb,seed,dict(model=w,whole=rival))
            combo.append(dict(group=g,device=name,truth=truth,whole=len(whole),
                              new=int(tags not in all_parts),correct_set=int(chosen==truth),
                              **scores))
            logs.append(dict(index=[g,j,truth],record=review))
    return rows,combo,logs


def run(p,workers):
    check()
    assert __debug__
    p.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs=list(pool.map(group,range(16)))
    rows,combo,logs=([r for group in runs for r in group[i]] for i in range(3))
    write(p/"scores.csv",rows)
    write(p/"combined.csv",combo)
    with (p/"programs.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for d in logs:
            f.write(json.dumps(d,separators=(",",":"),allow_nan=False)+"\n")
    mean=lambda data,k:float(np.mean([r[k] for r in data]))
    changed=[r for r in rows if r["truth"] not in ("keep","new")]
    new=[r for r in rows if r["truth"]=="new"]
    assert (len(rows),len(changed),len(new),len(combo))==(320,192,64,256)
    draws=np.random.default_rng(151006).integers(0,16,(20000,16))
    summary=[]
    for name,d in [("all",rows),("changes",changed),("new",new),("combination",combo)]+[
            (t,[r for r in rows if r["truth"]==t]) for t in ["law","state","sensor","keep"]]:
        rival="whole" if d is combo else "cold"
        keys=["new","correct_set"] if d is combo else ["right","strict","nearest","reuse","matched"]
        counts={k:sum(r[k] for r in d) for k in keys}
        if d is not combo:
            counts["build"]=sum(r["mode"]=="build" for r in d)
        v=np.array([r["model8"]-r[rival+"8"] for r in d]).reshape(16,-1).mean(axis=1)
        lo,hi=np.quantile(v[draws].mean(axis=1),[.025/4,1-.025/4])
        row=dict(split=name,n=len(d),vs=rival,model8=mean(d,"model8"),other8=mean(d,rival+"8"),
                 model32=mean(d,"model32"),other32=mean(d,rival+"32"),delta=v.mean(),
                 low=lo if len(summary)<4 else "",high=hi if len(summary)<4 else "",
                 **{k:counts.get(k,"") for k in ("right","strict","nearest","reuse","matched","build","new","correct_set")})
        summary.append(row)
        print(name,counts,*(round(row[k],4) for k in ("model8","other8","model32","other32")))
    write(p/"means.csv",summary)
    check()


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else P/"results/f",int(sys.argv[2]) if len(sys.argv)>2 else 6)

