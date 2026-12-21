"""Audit locked records and calculate prespecified and descriptive outcomes."""
from pathlib import Path
import csv,json,sys
from collections import Counter
import numpy as np
from lock15 import check
from cwm15 import World

def read(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def save(p,rows):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def validate(root):
    for i,n in (("a",320),("b",128)):
        folder=root/i
        assert json.loads((folder/"inputs.json").read_text()) == {"learner":check(),"exam":check(i)}
        all_log=[json.loads(line) for line in (folder/"programs.jsonl").read_text().splitlines()]
        logs={tuple(r["index"]):r for r in all_log}
        assert len(all_log)==len(logs)==n
        for (g,j,key),r in logs.items():
            d=r["fit"]
            world=World.restore(d["export"])
            assert d["after"]==world.keys()
            assert d["reads"]==(192 if key=="source" else 48)
            assert d["reads"]*5==d["scalars"]
            if i=="a" and key!="source":
                assert d["before"]==logs[g,j,"source"]["fit"]["after"]
                changed=[p for p,v in d["after"].items() if d["before"][p]!=v]
                assert sorted(changed)==d["changed"] and len(changed)<=1
                if d["diagnosis"]!="undecided":
                    assert changed==([] if d["diagnosis"]=="keep" else [d["diagnosis"]])
                assert r["fixed"]["redirected"]==0
            if i=="b" and d["choice"]=="law-reuse":
                old=logs[g,j,"source"]["fit"]
                assert old["promote"] and d["export"]["law"]["op"]==old["export"]["law"]["op"]
            assert np.isfinite(list(d["losses"].values())).all()
        for r in read(folder/"scores.csv"):
            info=logs[int(r["group"]),int(r["slot"]),r.get("truth","target")]["fit"]
            assert r["chosen"]==info["choice"] and r["cause"]==info["diagnosis"]
            if i=="a":
                precise=(r["cause"]==r["truth"] and
                   (r["truth"]!="sensor" or r["chosen"]=="sensor"+r["true_channel"]))
                strict=precise and r["truth"]!="keep" and float(r["model8"])<=min(
                    float(r["frozen8"])*.9,float(r["frozen8"])-.05)
                assert int(r["right"])==precise
            else:
                ref=min(float(r[s+"8"]) for s in ("base","local","wrong"))
                strict=bool(int(r["reused"])) and float(r["model8"])<=min(.9*ref,ref-.05)
                assert int(r["promoted"])==logs[int(r["group"]),int(r["slot"]),"source"]["fit"]["promote"]
            assert int(r["strict"])==strict


def stats(root):
    validate(root)
    rows=read(root/"a/scores.csv")
    mixed=read(root/"a/combined.csv")
    lang=read(root/"b/scores.csv")
    assert len(rows)==len({(r["group"],r["slot"],r["truth"]) for r in rows})==256
    assert len(mixed)==len({(r["group"],r["slot"],r["truth"]) for r in mixed})==512
    assert len(lang)==len({(r["group"],r["slot"]) for r in lang})==64
    changed=[r for r in rows if r["truth"]!="keep"]
    unseen=[r for r in mixed if int(r["n"])>=2]
    mean=lambda a,k:float(np.mean([float(r[k]) for r in a]))
    draw=np.random.default_rng(152016).integers(0,16,(20000,16))
    out=[]
    for name,rs,arms in (("single",changed,("frozen","cold","fixed")),
                          ("combination",unseen,("whole","frozen")),
                          ("operation",lang,("local","base","wrong"))):
        for arm in arms:
            gr=[[r for r in rs if int(r["group"])==g] for g in range(16)]
            assert len({len(x) for x in gr})==1
            d=np.array([mean(a,"model8")-mean(a,arm+"8") for a in gr])
            lo,hi=np.quantile(d[draw].mean(1),[.025/8,1-.025/8])
            out.append(dict(test=name,vs=arm,n=len(rs),cwm=mean(rs,"model8"),other=mean(rs,arm+"8"),
                            delta=d.mean(),low=lo,high=hi,groups_won=int((d<0).sum()),groups_lost=int((d>0).sum())))
            print(name,arm,len(rs),*(round(out[-1][k],5) for k in ("cwm","other","delta","low","high")))
    save(root/"primary.csv",out)
    for name,data,focus,arms,counts in [
        ("single",rows,changed,("model","cold","frozen","fixed","law","sensor","state","base"),("right","strict")),
        ("combination",mixed,unseen,("model","whole","frozen","guided"),("novel","correct_set")),
        ("operation",lang,lang,("model","local","wrong","base"),("promoted","reused","strict","mismatch_available"))]:
        splits=[("primary",focus)]
        for k in ("truth","device"):
            if k not in data[0]:
                continue
            for v in sorted(set(r[k] for r in data)):
                splits.append((v,[r for r in (data if k=="truth" else focus) if r[k]==v]))
        summary=[]
        for part,a in splits:
            keys=[s+str(h) for s in arms for h in (8,32)]
            c={k:sum(int(r[k]) for r in a) for k in counts}
            if "cause" in a[0]:
                c.update(undecided=sum(r["cause"]=="undecided" for r in a),
                         redirected=sum(int(r["redirected"])>0 for r in a))
            summary.append(dict(split=part,n=len(a),**c,**{k:mean(a,k) for k in keys}))
            print(part,len(a),*(c[k] for k in c),*(round(summary[-1][k+"8"],4) for k in arms[:4]))
        save(root/(name+".csv"),summary)
    confusion=Counter((r["truth"],r["cause"]) for r in rows)
    print(confusion)
    save(root/"confusion.csv",[dict(truth=k,**{v:confusion[k,v] for v in ("keep","state","sensor","law","undecided")})
        for k in ("keep","state","sensor","law")])

if __name__=="__main__":
    stats(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"results")
