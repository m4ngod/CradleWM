"""Matched predictive-state study G and a replay of mixed study F."""
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from run15 import Meter,assess,P,SINGLES,write,target_func,label
from unified15 import Store
from mixed15 import setup,check
from delay15 import learn,History
import numpy as np


def sealed(kind):
    check()
    for lock in (["hidden"] if kind=="replay" else ["hidden","g"]):
        for k,v in json.loads((P/(lock+".lock")).read_text()).items():
            assert hashlib.sha256((P/k).read_bytes()).hexdigest()==v


def acquire(cb,base,n,bank=Store(),memories=()):
    meter=Meter(cb,base+[0],n)
    out=learn(meter,seed=base+[1],budget=n,bank=bank,memories=memories,details=True)
    assert meter.used==out[1]["reads"]==n
    if isinstance(out[0],History):
        assert History.restore(json.loads(json.dumps(out[1]["export"]))).keys()==out[0].keys()
    return out


def group(args):
    kind,g=args
    replay=kind=="replay"
    if replay:
        origins,targets,_=setup(g)
        root=[150066,g]
    else:
        import exam_g
        tasks=exam_g.make(g)
        assert len(tasks)==4
        origins=[target_func(cb,SINGLES[0]) for name,cb in tasks]
        targets=[(j,name,label(flags),target_func(cb,flags)) for j,(name,cb) in
                 enumerate(tasks) for flags in SINGLES]
        for j,_,_,cb in targets:
            empty=np.empty((1,0,2))
            assert np.allclose(cb(empty),origins[j](empty),atol=1e-9,rtol=0)
        root=[150077,g]
    order=np.random.default_rng(root+[0])
    bank=Store()
    histories={}
    direct={}
    rows,logs=[],[]
    for j in order.permutation(len(origins)).tolist():
        w,d,x,m,h,_=acquire(origins[j],root+[1,j],192)
        bank=bank.add(x,m)
        direct[j]=x
        histories[j]=h
        logs.append(dict(index=[g,j,"source"],record=d,old=m,history=h.export()))
    for k in order.permutation(len(targets)).tolist():
        j,name,truth,cb=targets[k]
        base=root+[2,k]
        w,d,x,m,h,data=acquire(cb,base,48,bank,tuple(histories.values()))
        temporal=isinstance(w,History)
        prior=histories[j] if temporal else direct[j]
        mode=d["choice"] if temporal else m["choice"]
        info=d if temporal else m
        correct=info["before"]==prior.keys() and mode.rstrip("01234").split("-")[0]==truth
        if truth=="sensor":
            test=np.random.default_rng(base+[8]).uniform(-1.,1.,(32,8,2))
            delta=abs(cb(test)-origins[j](test)).max(axis=0)
            assert (delta>1.e-8).sum()==1
            correct=correct and mode=="sensor"+str(int(delta.argmax()))
        if correct:
            assert info["changed"]==([] if truth=="keep" else [truth])
        scores=assess(cb,base,dict(model=w,direct=x,cold=h,frozen=histories[j],reference=prior))
        strict=correct and truth!="keep" and scores["model8"]<=min(
                scores["reference8"]*.9,scores["reference8"]-.05)
        rows.append(dict(group=g,device=name,truth=truth,choice=mode,order=d["order"],
                         temporal=int(temporal),right=int(correct),strict=int(strict),**scores))
        logs.append(dict(index=[g,j,truth],record=d,old=m))
    return rows,logs


def run(kind,p,workers):
    assert __debug__ and kind in ("g","replay")
    sealed(kind)
    p.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(group,[(kind,g) for g in range(16)]))
    rows,logs=([r for group in results for r in group[i]] for i in range(2))
    if kind=="replay":
        import csv
        with (P/"results/f/scores.csv").open() as f:
            old=list(csv.DictReader(f))
        assert len(rows)==len(old)==320
        for r,u in zip(rows,old):
            assert (r["device"],r["truth"])==(u["device"],u["truth"])
            assert r["direct8"]==float(u["model8"]) and r["direct32"]==float(u["model32"])
    else:
        assert len(rows)==256
    write(p/"scores.csv",rows)
    with (p/"programs.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for d in logs:
            f.write(json.dumps(d,separators=(",",":"),allow_nan=False)+"\n")
    splits=[("all",rows),("changes",[r for r in rows if r["truth"] not in ("keep","new")])]
    for k in ("truth","device"):
        for z in sorted({r[k] for r in rows}):
            splits.append((z,[r for r in rows if r[k]==z]))
    out=[]
    tests=[]
    draws=np.random.default_rng(151007).integers(0,16,(20000,16))
    for part,a in splits:
        line=dict(split=part,n=len(a),**{k:sum(r[k] for r in a) for k in ("temporal","right","strict")},
                  **{"rank"+str(v):sum(r["order"]==v for r in a) for v in range(1,5)},
                  **{k:np.mean([r[k] for r in a]) for k in rows[0] if k.endswith(("8","32"))})
        out.append(line)
        if part in ("all","changes","state","sensor","law","keep"):
            print(part,len(a),line["temporal"],line["right"],line["strict"],
                  *(round(line[k+"8"],4) for k in ("model","direct","cold","frozen")))
        if kind=="g" and part in ("changes","state"):
            for k in ("direct","cold"):
                delta=np.array([r["model8"]-r[k+"8"] for r in a]).reshape(16,-1).mean(axis=1)
                lo,hi=np.quantile(delta[draws].mean(axis=1),[.025/4,1-.025/4])
                tests.append(dict(split=part,vs=k,n=len(a),delta=delta.mean(),low=lo,high=hi))
    write(p/"means.csv",out)
    if tests:
        write(p/"primary.csv",tests)
    sealed(kind)


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else P/"results"/sys.argv[1],
        int(sys.argv[3]) if len(sys.argv)>3 else 6)

