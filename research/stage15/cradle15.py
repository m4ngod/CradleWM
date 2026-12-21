"""Main Stage 15 research entry. NumPy, no simulator or task labels."""
from dataclasses import dataclass
import json
from pathlib import Path
from cwm15 import collect
from unified15 import Store, decide
from delay15 import History, best, loss
from language15 import digest
import extended15 as ext


@dataclass(frozen=True)
class Memory:
    direct: Store=Store()
    history: tuple=()

    def remember(self,info):
        """Register both representations fitted on a source, once."""
        item=info["source"]
        old=item["direct"]
        bank=self.direct.add(ext.restore(old["export"]),old)
        h=History.restore(item["history"])
        known={digest(p.keys()):p for p in self.history+(h,)}
        return Memory(bank,tuple(known[k] for k in sorted(known)))

    def dumps(self):
        raw=dict(direct=self.direct.dumps(),history=[p.export() for p in self.history])
        return json.dumps(dict(data=raw,key=digest(raw)),allow_nan=False,separators=(",",":"))

    @classmethod
    def loads(cls,payload):
        doc=json.loads(payload)
        r=doc["data"]
        if digest(r)!=doc["key"]:
            raise ValueError("Damaged memory")
        return cls(Store.loads(r["direct"]),tuple(History.restore(x) for x in r["history"]))


def learn(observe,*,memory=Memory(),budget=48,seed=15,details=False):
    """Observe terminal signals and return a predictor and its decision record.

    New sources can be registered through Memory.remember. A populated memory
    is read-only while diagnosing each encounter. No source hint is required.
    """
    words=[]
    def read(x):
        words.append(x.copy())
        return observe(x)
    data,cost=collect(read,seed,budget,active=False)
    words=words[:-len(data.check)]
    direct,d=decide(data,memory.direct)
    fresh=best(data,words)
    ld=loss(direct,data)
    # A full re-fit (either representation) now pays the same cost.
    rebuild=.12 if memory.history else 0.
    local=d["before"]!={}
    choices=[(ld+(0 if local else .12 if memory.history else 0.),"direct",direct,None)]
    choices.append((fresh[0]+rebuild+.02,"build",fresh[2],None))
    locals_=[]
    for h in memory.history:
        value,mode,w=best(data,words,h)
        locals_.append((value,mode,w,h))
    choices.extend(locals_)
    def select(opts):
        val,mode,w,parent=min(opts,key=lambda t:t[0])
        temporal=mode!="direct"
        before=(parent.keys() if parent else {}) if temporal else d["before"]
        after=w.keys()
        changed=[k for k,v in after.items() if before.get(k)!=v]
        action=mode if temporal else d["choice"]
        reason=(mode.rstrip("01234") if temporal else d["diagnosis"]) if before else "build"
        if before and reason!="undecided":
            assert changed==([] if reason=="keep" else [reason])
        log=dict(cost,route="history" if temporal else "direct",choice=action,
                 diagnosis=reason,before=before,after=after,changed=changed,
                 validation=val,export=w.export(),order=w.law.order if temporal else 0)
        if not memory.history:
            log["source"]=dict(direct=d,history=fresh[2].export())
        return w,log
    model,info=select(choices)
    if not details:
        return model,info
    prev=select([(ld,"direct",direct,None),(fresh[0]+.02,"build",fresh[2],None),*locals_])
    cold,cs=ext.adapt(data)
    scratch=min((cold,fresh[2]),key=lambda a:loss(a,data)+(.02 if isinstance(a,History) else 0))
    return model,info,prev,scratch,direct,d

