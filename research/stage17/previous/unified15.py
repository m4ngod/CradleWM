"""One unlabeled device at a time. No simulator imports or benchmark names."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

import extended15 as ext
from cwm15 import collect, combine, recall
from language15 import digest


def key(w):
    return digest(w.keys())


def distance(parent,y):
    """Robust reconstruction error. Any single probe may have been changed."""
    s=parent.sensor
    scores=[]
    for j in range(y.shape[1]):
        pred=s(s.inverse(y,omit=j))
        scores.append(abs(pred-y)[:,np.arange(y.shape[1])!=j].mean())
    return float(min(scores))


@dataclass(frozen=True)
class Store:
    """Immutable records. An accepted local edit belongs to its source frame."""
    entries: tuple=()

    def memory(self):
        return [json.loads(item) for item in self.entries]

    def sources(self):
        return [ext.restore(item["export"]) for item in self.memory() if item["root"] is None]

    def library(self):
        approved={}
        for item in self.memory():
            d=item["report"]
            if d["promote"]:
                op=ext.restore(item["export"]).law.op
                approved[op.key]=op
        return tuple(approved[k] for k in sorted(approved))

    def add(self,w,d):
        # Uncertain local fits may predict for this episode only.
        if d["diagnosis"] in ("undecided","keep"):
            return self
        if w.keys()!=d["after"] or d["export"]!=w.export():
            raise ValueError("Decision and predictor disagree")
        root=None
        if d["before"]:
            root=digest(d["before"])
            if not any(key(s)==root for s in self.sources()):
                raise ValueError("Unknown coordinate frame")
            changed=[k for k in w.keys() if d["before"][k]!=w.keys()[k]]
            if changed!=[d["diagnosis"]] or d["losses"][d["choice"]]>=d["losses"]["keep"]:
                raise ValueError("Not a reviewed single edit")
        if d["promote"] and (d["choice"] not in ("law-new","law-pair") or w.law.op is None):
            raise ValueError("Missing new operation")
        if any(d["after"]==item["report"]["after"] for item in self.memory()):
            return self
        record=dict(root=root,export=w.export(),report={k:d[k] for k in
                    ("choice","diagnosis","changed","promote","before","after","losses")})
        return Store(self.entries+(json.dumps(record,allow_nan=False,sort_keys=True,separators=(",",":")),))

    def worlds(self,parts=True):
        items=self.memory()
        whole=[ext.restore(item["export"]) for item in items]
        candidates={key(w):w for w in whole}
        if parts:
            for parent in self.sources():
                edits=[(w,item["report"]) for w,item in zip(whole,items) if item["root"]==key(parent)]
                for w in combine(parent,edits):
                    candidates[key(w)]=w
        return [candidates[k] for k in sorted(candidates)]

    def dumps(self):
        return json.dumps(dict(entries=self.entries,checksum=digest(self.entries)),separators=(",",":"))

    @classmethod
    def loads(cls,payload):
        data=json.loads(payload)
        if digest(data["entries"])!=data["checksum"]:
            raise ValueError("Damaged snapshot")
        bank=cls()
        for raw in data["entries"]:
            record=json.loads(raw)
            w=ext.restore(record["export"])
            bank=bank.add(w,dict(record["report"],export=record["export"]))
        if list(bank.entries)!=data["entries"]:
            raise ValueError("Inconsistent snapshot")
        return bank


def decide(data,bank):
    y=data.ys()
    lib=bank.library()
    free=ext.adapt(data,library=lib)
    roots=bank.sources()
    if not roots:
        return free
    dist,pid,p=min((distance(w,y),key(w),w) for w in roots)
    def cost(pair):
        r=pair[1]
        return r["losses"][r["choice"]]
    local=ext.adapt(data,p,lib)
    old=cost(local)
    start=cost(free)
    # Do not overwrite learned parts to explain data outside their sensor frame.
    use=dist<=.15 and not (start<min(.90*old,old-.10))
    w,d=local if use else free
    d.update(nearest=pid,distance=dist,local_loss=old,rebuild_loss=start,
             local_diagnosis=local[1]["diagnosis"])
    return w,d


def learn(observe,*,bank=Store(),budget=48,seed=15,return_data=False):
    """No parent, task, source index or change flag is accepted."""
    if budget==6:
        w=recall(observe,bank.worlds(),seed=seed,budget=6)
        return w,dict(mode="recall",reads=6,scalars=30,after=w.keys())
    data,q=collect(observe,seed,budget,active=False)
    w,d=decide(data,bank)
    d.update(q,mode="edit" if d["before"] else "build")
    return (w,d,data) if return_data else (w,d)

