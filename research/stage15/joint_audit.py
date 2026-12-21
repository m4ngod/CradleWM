"""Separate arithmetic for the stricter, exploratory denominators in the report."""
from run15 import P,write
from analyse15 import read
import numpy as np


def gain(r,col,ref):
    v=float(r[ref])
    return float(r[col])<=min(v*.9,v-.05)


def summary():
    h=read(P/"results/h/scores.csv")
    t=read(P/"extra/transfer.csv")
    out=[]
    for kind,source,metric,p,q,keys in [
            ("single",[r for r in h if r["truth"] not in ("keep","new")],"strict","model8","cold8",["law","state","sensor"]),
            ("combo",t,"exact","parts8","whole8",sorted(set(r["truth"] for r in t)))]:
        for k in ["all",*keys]:
            rows=[r for r in source if k=="all" or r["truth"]==k]
            dif=np.array([float(r[p])-float(r[q]) for r in rows])
            out.append(dict(study=kind,truth=k,n=len(rows),primary=sum(int(r[metric]) for r in rows),
                      both=sum(int(r[metric]) and gain(r,p,q) for r in rows),
                      win=int((dif<0).sum()),tie=int((dif==0).sum()),loss=int((dif>0).sum()),
                      delta=dif.mean()))
    assert out[0]["both"]==186 and out[4]["both"]==275
    return out


if __name__=="__main__":
    write(P/"extra/joint_audit.csv",summary())

