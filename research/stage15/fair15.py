"""Post hoc lag regression with explicit freely fitted age effects on H.
Use every paid response (including validation). The simulator never fits a predictor."""
from joint15 import setup_h
from run15 import P,Meter,write
from cwm15 import collect
from delay15 import History
import extended15 as ext
import numpy as np
import json,csv


def lag(w):
    x=np.zeros((len(w),16+10))
    for i,u in enumerate(w):
        x[i,:2*min(8,len(u))]=u[::-1][:8].ravel()
        x[i,16+min(9,len(u))]=1.
    return x


def least_squares(inputs,targets):
    x=lag(inputs)
    # Choose a common ridge by exact leave-one-out error across all 48 rows.
    best=None
    for rho in (.005,.025,.1,.4,1.,4.,16.):
        inv=np.linalg.solve(x.T@x+rho*np.eye(x.shape[1]),x.T)
        b=inv@targets
        error=abs((targets-x@b)/(1.-np.diag(x@inv))[:,None]).mean()
        if best is None or error<best[0]:
            best=error,b
    return best[1]


def run():
    with (P/"results/h/scores.csv").open() as f:
        old=list(csv.DictReader(f))
    logs=[json.loads(s) for s in (P/"results/h/programs.jsonl").read_text().splitlines()]
    rec=[s for s in logs if len(s["index"])==5]
    rows=[]
    for g in range(16):
        _,cases=setup_h(g)
        rng=np.random.default_rng([150088,g])
        def seed():
            return int(rng.integers(0,2**62))
        for i in rng.permutation(12):
            seed(),seed()
        for i in rng.permutation(40):
            suite,j,name,t,cb=cases[i]
            n,r,b=seed(),seed(),seed()
            z=rec[len(rows)]
            prior=old[len(rows)]
            assert z["index"]==[g,j,t,suite,name]
            d=z["record"]
            w=History.restore(d["export"]) if d["route"]=="history" else ext.restore(d["export"])
            meter=Meter(cb,n,48)
            obs=[]
            def read(u):
                y=meter(u)
                obs.append(y)
                return y
            data,m=collect(read,r,48,active=False)
            assert m["queries"]==d["queries"] and meter.used==48
            coef=least_squares(meter.words,np.asarray(obs))
            u=np.random.default_rng([b,3,8]).uniform(-1,1,(256,8,2))
            y=cb(u)
            value=float(abs(w.predict(u)-y).mean())
            assert abs(value-float(prior["model8"]))<1.e-12
            simple=float(abs(lag(u)@coef-y).mean())
            rows.append(dict(group=g,suite=suite,device=name,truth=t,model8=value,
                             lag8=simple,cold8=prior["cold8"]))
    write(P/"extra/lag.csv",rows)
    data=[("all",rows),("changes",[r for r in rows if r["truth"] not in ("new","keep")])]
    data.extend((s,[r for r in rows if r["suite"]==s]) for s in ("A","G","E","N"))
    data.extend(("G-"+t,[r for r in rows if r["suite"]=="G" and r["truth"]==t])
                for t in ("keep","state","sensor","law"))
    items=[]
    for tag,rs in data:
        line=dict(split=tag,n=len(rs),**{k:np.mean([float(r[k]) for r in rs])
                                       for k in ("model8","lag8","cold8")})
        print(tag,*(round(line[k],4) for k in ("model8","lag8","cold8")))
        items.append(line)
    write(P/"extra/lag_summary.csv",items)


if __name__=="__main__":
    run()

