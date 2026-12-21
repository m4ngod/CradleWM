"""Fixed primary comparisons and descriptive denominators. No simulator access."""
import csv
import sys
import json
from pathlib import Path
from collections import Counter

import numpy as np

ARMS = "cwm flat cold random wrong old serial auto houdini kernel full10".split()
ORDER = [("source", k) for k in ("auto","serial","houdini","flat","random","fixed")] + [
    ("target","cold"),("target","wrong")]


def verify(path):
    from lock14 import evidence
    with (path/"scores.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==320
    assert json.loads((path/"inputs.json").read_text()) == dict(learner=evidence(),exam=evidence(exam=True))
    dec=[json.loads(t) for t in (path/"decisions.jsonl").read_text("utf8").splitlines()]
    assert len(dec)==len(rows)
    index=set()
    for row,d in zip(rows,dec):
        for k in ("group","mechanism","source_present","redirected","admitted","composite","state"):
            row[k]=int(row[k])
        for k in ARMS:
            row[k]=float(row[k])
            assert np.isfinite(row[k]) and row[k]>=0
        ix=(row["group"],row["mechanism"],row["role"],row["policy"])
        assert ix not in index and list(ix)==d["index"]
        index.add(ix)
        ids=d["requested"]
        assert len(ids)==len(set(ids))==64 and min(ids)>=0 and max(ids)<208
        assert ids[-16:]==list(range(192,208)) and ids[:24]==list(range(24))
        if row["policy"]=="fixed" or not row["redirected"]:
            assert ids[:48]==list(range(48))
        assert row["admitted"]==d["cwm"]["accepted"]
        if not row["admitted"]:
            assert row["cwm"]==row["old"]
        if row["role"]=="source" or not row["source_present"]:
            assert row["cold"]==row["cwm"]
        if row["role"] in ("target","source"):
            assert row["mechanism"]<4
        else:
            assert row["mechanism"] in (4,5)
        if row["role"]=="target" and row["admitted"] and row["deployed"]=="reuse":
            src=next(v for v in dec if v["index"]==[ix[0],ix[1],"source",ix[-1]])
            assert src["cwm"]["accepted"]
            assert d["cwm"]["program"]["keys"]==src["cwm"]["program"]["keys"]
    return rows


def table(rows, file):
    with file.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def success(r):
    k="grow" if r["role"]=="source" else "reuse"
    if not r["admitted"] or not r["composite"] or r["deployed"]!=k:
        return False
    controls=["auto","serial","houdini","flat"]
    controls+=["random"] if k=="grow" else ["cold","wrong"]
    best=min(r[c] for c in controls)
    return r["cwm"]<=min(.90*best,best-.05)


def analyse(path):
    rows=verify(path)
    subset=lambda role,policy="active":[r for r in rows if r["role"]==role and r["policy"]==policy]
    draws=np.random.default_rng(140033).integers(0,16,(20000,16))
    comparisons=[]
    for role,arm in ORDER:
        a=subset(role)
        other=subset(role,"fixed") if arm=="fixed" else a
        key="cwm" if arm=="fixed" else arm
        assert len(a)==64
        assert [(r["group"],r["mechanism"]) for r in a]==[(g,j) for g in range(16) for j in range(4)]
        assert all((u["group"],u["mechanism"])==(v["group"],v["mechanism"]) for u,v in zip(a,other))
        m=np.array([r["cwm"] for r in a])
        v=np.array([r[key] for r in other])
        dif=(m-v).reshape(16,4).mean(axis=1)
        q=.025/len(ORDER)
        lo,hi=np.quantile(dif[draws].mean(axis=1),[q,1-q])
        comparisons.append(dict(role=role,arm=arm,cwm=m.mean(),control=v.mean(),delta=dif.mean(),
                                low=lo,high=hi,groups_won=int(sum(dif < -1e-12)),
                                groups_lost=int(sum(dif > 1e-12))))
    table(comparisons,path/"primary.csv")
    means=[]
    for policy in ("active","fixed"):
        for role in ("source","target","control"):
            sample=subset(role,policy)
            for name in ["ALL"] + sorted(set(r["family"] for r in sample)):
                a=[r for r in sample if name=="ALL" or name==r["family"]]
                accepted=[r for r in a if r["admitted"]]
                count=Counter(r["deployed"] for r in accepted)
                out=dict(policy=policy,role=role,family=name,n=len(a),
                         redirected=sum(r["redirected"] for r in a),
                         accepted=len(accepted),offered=sum(r["source_present"] for r in a),
                         deep=sum(r["composite"] for r in accepted),any_reuse=count["reuse"],
                         deep_reuse=sum(r["composite"] for r in accepted if r["deployed"]=="reuse"),
                         strict=sum(success(r) for r in a),
                         changed_vs_flat=sum(abs(r["cwm"]-r["flat"])>1.e-12 for r in a),
                         changed_vs_old=sum(abs(r["cwm"]-r["old"])>1.e-12 for r in a),
                         selections=json.dumps(count,sort_keys=True),
                         **{k:np.mean([r[k] for r in a]) for k in ARMS})
                means.append(out)
                if name=="ALL" and policy=="active":
                    print(out)
    table(means,path/"means.csv")
    for r in comparisons:
        print(r["role"],r["arm"]," ".join(f"{r[k]:.5f}" for k in ("cwm","control","delta","low","high")))


if __name__=="__main__":
    analyse(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"results")
