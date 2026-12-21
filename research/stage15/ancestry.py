"""A post hoc, stricter provenance check for mixed recall. No simulator calls."""
import json,csv
from pathlib import Path
from collections import Counter
from run15 import write
P=Path(__file__).resolve().parent


def audit():
    rec=[json.loads(s) for s in (P/"results/f/programs.jsonl").read_text().splitlines()]
    logs={tuple(d["index"]):d["record"] for d in rec}
    assert len(logs)==len(rec)==704
    out=[]
    for (g,j,label),d in logs.items():
        if "+" not in label:
            continue
        base=logs[g,j,"source"]["after"]
        changes=set(label.split("+"))
        chosen={k for k,v in base.items() if d["after"][k]!=v}
        # Require the exact component learned on the corresponding encounter.
        a={k:logs[g,j,k] for k in changes}
        owned=all(s["before"]==base and s["diagnosis"]==k for k,s in a.items())
        exact=chosen==changes and owned and all(d["after"][k]==a[k]["after"][k] for k in changes)
        out.append(dict(group=g,slot=j,truth=label,same_set=int(chosen==changes),
                        all_edits_available=int(owned),traceable=int(exact)))
    assert len(out)==256
    print({k:sum(t[k] for t in out) for k in ("same_set","all_edits_available","traceable")})
    print(Counter((t["truth"],t["traceable"]) for t in out))
    return out


if __name__=="__main__":
    write(P/"extra/ancestry.csv",audit())

