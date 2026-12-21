"""Exploratory replay on the A cohort after seeing its errors, not a primary result."""
from itertools import permutations
from force_replay import (RESULTS, tasks, incumbent, Formula, columns, depth,
                          regress, csv, np, ProcessPoolExecutor)


def analyse(task):
    from exam14 import make
    g,j,source,log,row = task
    family,_,sensor = make(g)[j]
    rng = np.random.default_rng([14261220,g,j,1])
    x = rng.uniform(-1.,1.,(464,8,3))
    noise = rng.normal(0,.35*np.sqrt(2),208)
    ids = log["requested"]
    X = x[ids[:48]]
    y = sensor(X)+noise[ids[:48]]
    keys = Formula.restore(source["program"]).keys
    level = max(depth(expr) for _,expr in keys)
    penalty = .012*len(keys)+.015*sum(depth(e) for _,e in keys)
    def residual(perm):
        w = X[:,:,perm]
        z = columns(w,keys)
        p = regress(z[:36],y[:36],keys)
        return float(np.mean((p(w[36:])-y[36:])**2))+penalty
    perm = min(permutations(range(3)),key=residual)
    chosen = residual(perm)<log["cold"]["score"]
    identity = (0,1,2)
    def refit(order):
        return regress(columns(X[:,:,order],keys),y,keys)
    model = refit(perm)
    old = incumbent.fit(X,y).full
    rx=x[192:208]
    p,b = model(rx[:,:,perm]),old(rx)
    ry=sensor(rx)+noise[192:]
    keep=incumbent.duel(b,np.zeros(16),ry)
    assert keep==log["prior"]["accepted"]
    accepted=incumbent.duel(p,b if keep else np.zeros(16),ry)
    target=x[208:]
    truth=sensor(target)
    raw=float(np.mean(abs(model(target[:,:,perm])-truth)))
    original=float(np.mean(abs(refit(identity)(target)-truth)))
    cold=float(row["cold"])
    deployed=(raw if accepted else float(row["old"])) if chosen else cold
    return dict(group=g,family=family,depth=level,permutation="".join(map(str,perm)),
                selected=int(chosen),admitted=int(accepted and chosen),
                raw_original=original,raw_rebound=raw,cold=cold,deployed=deployed,
                useful=int(chosen and accepted and deployed<=min(.9*cold,cold-.05)))


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as p:
        items=list(p.map(analyse,list(tasks())))
    with (RESULTS/"rebind.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)
    deep=[r for r in items if r["depth"]>=2]
    print("All deep",len(deep))
    print("Offered/chosen/admitted/useful",len(deep),*(sum(r[k] for r in deep)
          for k in ("selected","admitted","useful")))
    print("mean original, rebound, cold, deployed",*(np.mean([r[k] for r in deep])
          for k in ("raw_original","raw_rebound","cold","deployed")))
    print([r for r in deep if r["family"]=="Thermal"])
