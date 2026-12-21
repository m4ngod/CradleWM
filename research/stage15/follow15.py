"""Fresh draws on A/B (C/D) and the separate prospective device families E."""
from run15 import P, Meter, write, check, assess, target_func, label, SINGLES
from concurrent.futures import ProcessPoolExecutor
import sys,json,hashlib
from pathlib import Path
import numpy as np
import cwm15
import extended15 as ext


def locks(kind):
    for n in ("learner","a","b"):
        check(n)
    files=json.loads((P/"follow.lock").read_text())
    if kind=="e":
        files.update(json.loads((P/"e.lock").read_text()))
    assert all(hashlib.sha256((P/f).read_bytes()).hexdigest()==sha for f,sha in files.items())
    return files


def fresh(module,g):
    # Same factories and seed schedules as make(), with disjoint group numbers.
    assert 16<=g<32
    if module.__name__=="exam_a":
        devices=(("Spin",module._spin),("ThermalDiode",module._diode),
                 ("Shuttle",module._shuttle),("Adsorption",module._surface))
        return [(name,module._device(factory,np.random.default_rng([23511,int(g),i])))
                for i,(name,factory) in enumerate(devices)]
    assert module.__name__=="exam_b"
    cases=[]
    for i,(label,build,sd,td) in enumerate((
            ("Etalon",module._etalon,1,2),("Mixer",module._mixer,2,3),
            ("Relief",module._relief,3,2),("Annulus",module._annulus,2,1))):
        rng=np.random.default_rng([890373,int(g),i])
        component=build(rng)
        if build in (module._etalon,module._relief):
            theta=rng.uniform(-np.pi,np.pi)
            phi=theta+rng.uniform(.67,1.55)
            first=np.array([[np.cos(theta),np.sin(theta)]])
            second=np.array([[np.cos(phi),np.sin(phi)]])
        else:
            first=np.eye(2)*rng.choice([-1.,1.],2)
            second=first[::-1]*np.array([[1.],[-1.]])
        cases.append((label,module._receiver(rng,component,first,sd,False),
                      module._receiver(rng,component,second,td,True)))
    return cases


def collect(sensor,seed,budget,parent=None):
    meter=Meter(sensor,seed+[0],budget)
    data,info=cwm15.collect(meter,seed+[1],budget,parent)
    assert meter.used==budget
    return data,info


def c_group(g):
    import exam_a
    rows=[]
    log=[]
    for j,(name,device) in enumerate(fresh(exam_a,g+16)):
        root=[150033,g,j]
        seed=root+[0]
        base=target_func(device,SINGLES[0])
        d,q=collect(base,seed,192)
        source,record=ext.adapt(d)
        old=cwm15.fit(d)[0]
        assert ext.restore(record["export"]).keys()==source.keys()
        log.append(dict(index=[g,j,"source"],record=record,meter=q))
        for flags in SINGLES:
            cb=target_func(device,flags)
            current,obs=collect(cb,root+[1],48,source)
            model,l=ext.adapt(current,source)
            early=cwm15.fit(current,old)[0]
            cold=ext.adapt(current)[0]
            truth=label(flags)
            right=truth==l["diagnosis"]
            if truth=="sensor":
                xx=np.random.default_rng(root+[7]).uniform(-1,1,(20,8,2))
                col=int(np.argmax(abs(cb(xx)-base(xx)).max(axis=0)))
                right=right and l["choice"]=="sensor"+str(col)
            assert ext.restore(l["export"]).keys()==model.keys()
            score=assess(cb,root+[1],dict(model=model,prior=early,cold=cold,frozen=source))
            log.append(dict(index=[g,j,truth],record=l,meter=obs))
            valid=right and truth!="keep" and score["model8"]<=min(score["frozen8"]*.9,score["frozen8"]-.05)
            rows.append(dict(group=g,slot=j,device=name,truth=truth,
                cause=l["diagnosis"],right=int(right),strict=int(valid),
                source=record["choice"],deployed=l["choice"],**score))
    return rows,log


def lang_group(inputs):
    kind,g=inputs
    if kind=="d":
        import exam_b
        tasks=fresh(exam_b,g+16)
    else:
        import exam_e
        tasks=exam_e.make(g)
    assert len(tasks)==4
    seed=[150044 if kind=="d" else 150055,g]
    rows,log=[],[]
    allowed={}
    single={}
    for j,(name,src,_) in enumerate(tasks):
        data,meter=collect(src,seed+[j,0],192)
        fit,info=ext.adapt(data)
        mono,m=ext.adapt(data,joint_ops=False)
        if info["promote"]:
            allowed[j]=ext.restore(info["export"]).law.op
        if m["promote"]:
            single[j]=mono.law.op
        assert ext.restore(info["export"]).keys()==fit.keys()
        log.append(dict(index=[g,j,"source"],record=info,unary=m,meter=meter))
    def table(d):
        return tuple(sorted(d.values(),key=lambda t:t.key))
    for j,(name,_,dst) in enumerate(tasks):
        root=seed+[j,1]
        d,meter=collect(dst,root,48)
        w,info=ext.adapt(d,library=table(allowed))
        local=ext.adapt(d)[0]
        mono=ext.adapt(d,library=table(single),joint_ops=False)[0]
        wrong=ext.adapt(d,library=table({k:op for k,op in allowed.items() if k!=j}))[0]
        reuse=info["choice"] in ("law-reuse","law-rebind")
        matches=reuse and j in allowed and w.law.op.key==allowed[j].key
        assert ext.restore(info["export"]).keys()==w.keys()
        if reuse:
            assert w.law.op.key in {op.key for op in allowed.values()}
        score=assess(dst,root,dict(model=w,local=local,unary=mono,wrong=wrong))
        best=min(score[k+"8"] for k in ("local","unary","wrong"))
        rows.append(dict(group=g,slot=j,device=name,promoted=int(j in allowed),
            surface=int(j in allowed and type(allowed[j]) is ext.Surface),library=len(allowed),
            reused=int(reuse),selected=info["choice"],correct=int(matches),
            strict=int(matches and score["model8"]<=min(.90*best,best-.05)),**score))
        log.append(dict(index=[g,j,"target"],record=info,meter=meter))
    return rows,log


def run(kind,p,workers):
    assert __debug__ and kind in ("c","d","e")
    lock=locks(kind)
    p.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups=list(pool.map(c_group,range(16))) if kind=="c" else list(
            pool.map(lang_group,[(kind,g) for g in range(16)]))
    rows=[row for r,_ in groups for row in r]
    assert locks(kind)==lock
    write(p/"scores.csv",rows)
    with (p/"programs.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for _,logs in groups:
            for log in logs:
                f.write(json.dumps(log,separators=(",",":"),allow_nan=False)+"\n")
    a=[r for r in rows if r.get("truth")=="state"] if kind=="c" else rows
    tests=[("prior",8),("prior",32),("cold",8)] if kind=="c" else [(s,8) for s in ("local","unary","wrong")]
    assert len(a)==64
    primary=[]
    draws=np.random.default_rng(151003).integers(0,16,(20000,16))
    for ctrl,h in tests:
        x=np.array([r["model"+str(h)] for r in a])
        y=np.array([r[ctrl+str(h)] for r in a])
        d=(x-y).reshape(16,4).mean(axis=1)
        lo,hi=np.quantile(d[draws].mean(axis=1),[.025/3,1-.025/3])
        primary.append(dict(vs=ctrl,horizon=h,n=len(a),model=x.mean(),other=y.mean(),
                            delta=d.mean(),low=lo,high=hi))
        print(kind,ctrl,h,*[round(v,4) for v in (x.mean(),y.mean(),d.mean(),lo,hi)])
    write(p/"primary.csv",primary)
    which="truth" if kind=="c" else "device"
    fields=("right","strict") if kind=="c" else ("promoted","surface","reused","correct","strict")
    means=[]
    for v in ["all"]+sorted({r[which] for r in rows}):
        data=[r for r in rows if (r.get("truth")!="keep" if v=="all" else r[which]==v)]
        out=dict(split=v,n=len(data),**{k:sum(r[k] for r in data) for k in fields},
                 **{k:np.mean([r[k] for r in data]) for k in rows[0] if k.endswith(("8","32"))})
        means.append(out)
        print(v,*(out[k] for k in fields),round(out["model8"],4))
    write(p/"means.csv",means)


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else P/"results"/sys.argv[1],
             int(sys.argv[3]) if len(sys.argv)>3 else 8)

