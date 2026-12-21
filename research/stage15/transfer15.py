"""Post hoc test of H memories under joint changes. No family cues at recall."""
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import json
import numpy as np
from run15 import P,write,Meter,assess,MULTI,label,PARTS
from joint15 import integrity
from mixed15 import setup
from cwm15 import recall
from delay15 import History
from extended15 import restore
from unified15 import key
import exam_g


def load(w):
    return History.restore(w) if "transition" in w["law"] else restore(w)


def assemble(reports):
    """Only reports, no origin labels. Require a shared parent and representation."""
    roots={}
    edits=defaultdict(dict)
    whole={}
    for d in reports:
        if "source" in d:
            for field in ("direct","history"):
                x=d["source"][field]
                w=load(x["export"] if field=="direct" else x)
                roots[key(w)]=w
                whole[key(w)]=w
    for d in reports:
        if "source" in d or d["diagnosis"]=="undecided":
            continue
        w=load(d["export"])
        whole[key(w)]=w
        k=d["diagnosis"]
        if k not in PARTS:
            continue
        src=next(t for t,z in roots.items() if z.keys()==d["before"])
        assert d["changed"]==[k] and w.keys()==d["after"]
        if k not in edits[src] or d["validation"]<edits[src][k][0]:
            edits[src][k]=(d["validation"],getattr(w,k))
    expanded=whole.copy()
    stable=whole.copy()
    for src,options in edits.items():
        for n in (2,3):
            for subset in combinations(sorted(options),n):
                m=replace(roots[src],**{k:options[k][1] for k in subset})
                expanded[key(m)]=m
                # Two independent realizations need not use compatible hidden coordinates.
                if not (isinstance(m,History) and {"law","state"}<=set(subset)):
                    stable[key(m)]=m
    return [[bank[k] for k in sorted(bank)] for bank in (whole,expanded,stable)]


def group(inputs):
    g,logs=inputs
    records=[row["record"] for row in logs]
    order=np.random.default_rng([150099,g]).permutation(len(records))
    world,pieces,safe=assemble([records[i] for i in order])
    def centered(fun):
        z=fun(np.empty((1,0,2)))
        return lambda flags:lambda x:fun(x,*flags)-z
    tests=[(j,n,cb) for j,(n,cb) in enumerate(setup(g+16)[2])]
    tests+=[(j+8,n,centered(cb)) for j,(n,cb) in enumerate(exam_g.make(g+16))]
    sources={r["index"][1]:r["record"]["source"] for r in logs if "source" in r["record"]}
    decisions={(r["index"][1],r["index"][2]):r["record"] for r in logs if "source" not in r["record"]}
    rows=[]
    stream=np.random.default_rng([150199,g])
    for j,n,device in tests:
        for flags in MULTI:
            cb=device(flags)
            a,b,c=stream.integers(0,2**62,3).tolist()
            picks={}
            for tag,candidates in (("whole",world),("parts",pieces),("safe",safe)):
                obs=Meter(cb,a,6)
                picks[tag]=recall(obs,candidates,seed=b)
                assert obs.used==6
            score=assess(cb,[c],picks)
            wanted={k for k,flag in zip(PARTS,flags) if flag}
            items={k:decisions[j,k] for k in wanted}
            def lineage(w):
                src=sources[j]["history"] if isinstance(w,History) else sources[j]["direct"]["export"]
                root=load(src).keys()
                available=all(row["diagnosis"]==k and row["before"]==root for k,row in items.items())
                expected={k:items[k]["after"][k] if k in wanted else root[k] for k in PARTS}
                if "sensor" in items:
                    test=np.random.default_rng([c,7]).uniform(-1.,1.,(32,8,2))
                    col=abs(device((0,0,1))(test)-device((0,0,0))(test)).max(0).argmax()
                    available=available and items["sensor"]["choice"]=="sensor"+str(int(col))
                return int(available and w.keys()==expected)
            rows.append(dict(group=g,device=n,truth=label(flags),suite="A" if j<4 else "G",
                      exact=lineage(picks["parts"]),safe_exact=lineage(picks["safe"]),
                      assembled=int(all(key(picks["parts"])!=key(t) for t in world)),
                      **score))
    return rows


def run():
    integrity()
    logs=[json.loads(s) for s in (P/"results/h/programs.jsonl").read_text().splitlines()]
    tasks=[(g,[r for r in logs if r["index"][0]==g]) for g in range(16)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[row for group in pool.map(group,tasks) for row in group]
    assert len(rows)==512
    write(P/"extra/transfer.csv",rows)
    means=[]
    draws=np.random.default_rng(151009).integers(0,16,(20000,16))
    for s in ("all","A","G"):
        for t in ["all"]+[label(f) for f in MULTI]:
            ds=[r for r in rows if (s=="all" or r["suite"]==s) and (t=="all" or r["truth"]==t)]
            delta=np.array([r["parts8"]-r["whole8"] for r in ds]).reshape(16,-1).mean(1)
            lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
            stat=dict(suite=s,truth=t,n=len(ds),**{k:sum(r[k] for r in ds) for k in
                      ("exact","safe_exact","assembled")},**{k:np.mean([r[k] for r in ds])
                      for k in rows[0] if k.endswith(("8","32"))},delta=delta.mean(),low=lo,high=hi)
            means.append(stat)
            if t=="all" or s=="G":
                print(s,t,len(ds),stat["exact"],stat["assembled"],*(round(stat[k+"8"],4) for k in ("parts","whole","safe")))
    write(P/"extra/transfer_summary.csv",means)


if __name__=="__main__":
    run()

