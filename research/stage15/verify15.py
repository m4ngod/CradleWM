"""Offline integrity, identity, frozen-program, count and scoring checks."""
from joint15 import integrity
from analyse15 import validate,read
from run15 import P
from transfer15 import load
from delay15 import History
from ancestry import audit
import json
import hashlib
import numpy as np


def check():
    assert __debug__
    integrity()
    R=P/"results"
    validate(R)
    for kind,n in dict(c=320,d=128,e=128,f=704,g=320,replay=448,h=832).items():
        reports=[json.loads(s) for s in (R/kind/"programs.jsonl").read_text().splitlines()]
        assert len(reports)==n
        for row in reports:
            d=row["record"]
            if "export" in d:
                w=load(d["export"])
                assert w.keys()==d["after"]
                if d.get("before"):
                    changed=[k for k,v in w.keys().items() if d["before"][k]!=v]
                    assert len(changed)<=1 and changed==d["changed"]
        if kind in ("d","e"):
            sources={tuple(t["index"][:2]):t["record"] for t in reports if t["index"][2]=="source"}
            for t,s in zip([x for x in reports if x["index"][2]=="target"],read(R/kind/"scores.csv")):
                d=t["record"]
                src=sources[tuple(t["index"][:2])]
                if int(s["correct"]):
                    assert src["promote"] and int(s["reused"])
                    assert src["export"]["law"]["op"]==d["export"]["law"]["op"]
                best=min(float(s[x+"8"]) for x in ("local","unary","wrong"))
                assert int(s["strict"])==int(int(s["correct"]) and float(s["model8"])<=min(.9*best,best-.05))
    scored=read(R/"h/scores.csv")
    cases=[r for r in reports if len(r["index"])==5]
    src={(r["index"][0],r["index"][1]):r["record"]["source"] for r in reports if "source" in r["record"]}
    assert len(cases)==len(scored)==640 and len(src)==192
    for row,rec in zip(scored,cases):
        g,j,truth,suite,name=rec["index"]
        assert (int(row["group"]),row["truth"],row["suite"],row["device"])==(g,truth,suite,name)
        for prefix,rep,ref,model in [("","record","frozen8","model8"),("prior_","previous","reference8","prior8")]:
            d=rec[rep]
            assert d["reads"]==48 and d["scalars"]==240 and load(d["export"]).keys()==d["after"]
            correct=int(row[prefix+"right"])
            if truth=="new":
                assert correct==(d["diagnosis"]=="build")
            elif correct:
                base=src[g,j]
                origin=load(base["history"] if d["route"]=="history" else base["direct"]["export"])
                assert d["before"]==origin.keys() and d["diagnosis"]==truth
                assert d["changed"]==([] if truth=="keep" else [truth])
            assert int(row[prefix+"strict"])==int(correct and truth not in ("new","keep")
                        and float(row[model])<=min(.9*float(row[ref]),float(row[ref])-.05))
    for row in read(R/"h/means.csv")[:7]:
        tag=row["split"]
        a=[s for s in scored if tag=="all" or s["truth"]==tag or
           (tag=="change" and s["truth"] not in ("keep","new"))]
        assert len(a)==int(row["n"])
        for k in ("right","strict","prior_right","prior_strict"):
            assert sum(int(s[k]) for s in a)==int(row[k])
        for k in ("model8","model32","prior8","cold8"):
            assert np.isclose(np.mean([float(s[k]) for s in a]),float(row[k]))
    assert sum(r["traceable"] for r in audit())==126
    trace=read(P/"extra/transfer.csv")
    assert len(trace)==512 and sum(int(t["exact"]) for t in trace)==297
    assert all(int(t["exact"])<=int(t["assembled"]) for t in trace)
    assert len(read(P/"extra/lag.csv"))==640
    for f in ("equivalence_inputs","persistence"):
        obj=json.loads((P/"controls"/(f+".json")).read_text())
        for path,sha in obj.get("inputs",obj).items():
            if path.endswith(".py"):
                assert hashlib.sha256((P/path).read_bytes()).hexdigest()==sha
    print("PASS: A-H, replay, snapshots, module identities, unchanged tables, H denominators and transfer.")


if __name__=="__main__":
    check()

