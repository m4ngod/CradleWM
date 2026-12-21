"""Read-only cross-check of the two original 21B cohorts. Run python -B auditb.py.
No model fitting, no calls to either grader. If sealed runs are present, re-score
the original forecast arrays against regenerated probes and audit the prior fix.
Use --csv-only for the portable table checks alone.
"""
from pathlib import Path
import csv, json, hashlib, importlib, sys, os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np

P=Path(__file__).resolve().parent
FIX=("static","fixed","multi","wide")
TESTS=(("C","nocreate"),("C","nobank"),("C","stage21"),("C","full_fixed"),
       ("R","no_main"),("R","independent"),("R","random"),("R","coverage"),
       ("R","stage21"),("N","independent"))
def read(path):
    with path.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def near(x,y):
    assert abs(float(x)-float(y))<1e-11,(x,y)
def check(row,**values):
    for k,v in values.items():
        if isinstance(v,str):assert row[k]==v,(k,row[k],v)
        else:near(row[k],v)
def passes(e,*refs):
    return all(e<=.9*b and e<=b-.05 for b in refs)
def discovery(c,prior,exclusive):
    a=float(c["main8"]);t=float(c["threshold"])
    fresh=c["kind"] in ("bank","create")
    def numeric(v,b):return v<=t<b and passes(v,b)
    def confirmed(b):
        return fresh and int(c["new"]) and int(c["temporal"]) and numeric(a,b) and passes(a,float(c["clear8"]),float(c["instant8"]))
    return dict(eligible=prior>t,possible=numeric(float(c["bestnew"]),prior),
                numeric=fresh and numeric(a,prior),confirmed=confirmed(prior),
                exclusive_possible=numeric(float(c["bestbank"]),exclusive),
                exclusive=c["kind"]=="bank" and confirmed(exclusive))
def raw(root,sid,rep,block,correction):
    panel=sid[0];index=int(sid[1]);folder=root/f"{sid}_{rep}"
    if panel in "pq":
        from positive import suite
        worlds=dict(suite(panel,index))
    else:
        systems=importlib.import_module("worlds.panel_"+panel).make(index)
        worlds=dict(zip("ACDRN",systems,strict=True))
    logs=[json.loads(x) for x in (folder/"log.jsonl").read_text("utf8").splitlines()]
    seen=set()
    with np.load(folder/"pred.npz") as z:
        for role in sorted(block,key=lambda name:int(block[name]["k"])):
            a=block[role];i=int(a["k"]);log=logs[i]
            chosen=log["selected"];items=log["items"]
            check(a,name=chosen["name"],kind=chosen["kind"],src=chosen["src"],shape=chosen["shape"],
                  op=chosen["digest"],new=(chosen["kind"] in ("create","bank") and chosen["shape"] not in seen),
                  temporal=chosen["stateful"])
            seen.update(q["shape"] for q in items if q["kind"] in ("bank","create"))
            trials=log["trials"]
            for br,d in trials.items():
                valid=[q["name"] for q in items if br!="independent" or q["kind"]!="use"]
                assert set(valid)==set(d["scores"]) and len(set(d["ids"]))==3
                assert min(valid,key=d["scores"].get)==log["choices"][br]
            for h in (32,8):
                test=np.random.default_rng([211502,ord(panel),index,rep,i,h]).uniform(-1.,1.,(512,h,2))
                y=worlds[role](test)
                assert y.shape==(512,5)
                tag=str(i)+"_"
                for k in z.files:
                    if k.startswith(tag) and k.endswith(str(h)):
                        near(a[k[len(tag):]],np.mean(abs(z[k]-y)))
            check(a,threshold=.2*max(.1,np.sqrt(np.var(y,axis=0).mean())))
            def err(name):return np.abs(z[tag+name]-y).mean(axis=(1,2))
            scores=dict(zip([q["name"] for q in items],err("menu"),strict=True))
            for branch,name in log["choices"].items():near(scores[name],a[branch+"8"])
            best=min([scores[b] for b in FIX]+[float(a["full_"+b+"8"]) for b in FIX])
            check(a,best_fixed=best,fixed_fit=scores["fixed"])
            if role!="C":continue
            previous=list(zip(log["previous_set"],err("shadow"),strict=True))
            base=min([*err("old"),*[v for q,v in previous if q["action"]=="reuse"],
                      *[scores[q["name"]] for q in items if q["kind"]=="use"]])
            without=min(base,float(a["sysfull8"]),scores["sysid"])
            fitonly=min([without,*[scores[n] for n in FIX],scores["local"],scores["older"]])
            fresh=[scores[q["name"]] for q in items if q["kind"]=="create"]
            bank=[scores[q["name"]] for q in items if q["kind"]=="bank"]
            expanded=min([fitonly,*fresh,*[v for q,v in previous if q["action"]=="create"]])
            check(a,oldbest=base,prior=min(best,fitonly),expanded=min(best,expanded),
                  bestnew=min(fresh+bank),bestbank=min(bank),
                  discovers_without_fixed=discovery(a,without,without)["confirmed"])
            old=discovery(a,fitonly,expanded)
            new=discovery(a,min(best,fitonly),min(best,expanded))
            check(a,**new)
            correction.append((fitonly-min(fitonly,best),expanded-min(expanded,best),old,new,bool(int(block["R"]["strict"]))))
def contrast(table,index,codes):
    assert [(a["role"],a["control"]) for a in table]==list(TESTS)
    draw=np.random.default_rng(211503).integers(0,8,(30000,len(codes),8))
    for row in table:
        def matrix(key):
            return np.array([[[float(index[c+str(i),r,row["role"]][key+"8"]) for r in range(3)]
                    for i in range(8)] for c in codes]).mean(axis=2)
        a=matrix("main");b=matrix(row["control"]);delta=a-b
        sims=np.stack([vals[draw[:,j]] for j,vals in enumerate(delta)],axis=1).mean(axis=(1,2))
        lo,hi=np.percentile(sims,[.25,99.75])
        check(row,chosen=a.mean(),reference=b.mean(),difference=delta.mean(),lo=lo,hi=hi,
              gain=100*(b.mean()-a.mean())/b.mean(),passed=(hi<(.025 if row["role"]=="N" else 0.)),
              wins=np.sum(delta< -1e-9),losses=np.sum(delta>1e-9),ties=np.sum(abs(delta)<=1e-9))
    print("10 paired intervals verified. Passed",[(v["role"],v["control"]) for v in table if int(v["passed"])])
def cohort(run,output,codes):
    root=P/run;out=P/"results"/output
    ids=[c+str(i) for c in codes for i in range(8)]
    source=read(out/"scores.csv")
    index={(a["stream"],int(a["rep"]),a["role"]):a for a in source}
    assert len(index)==len(source)==len(ids)*15
    events=read(out/"streams.csv")
    event={(v["stream"],int(v["rep"])):v for v in events}
    assert len(event)==len(events)==len(ids)*3
    print(output,len(ids),"streams",len(source),"visits")
    contrast(read(out/"contrasts.csv"),index,codes)
    verify=(root/"forecasts.lock").exists() and "--csv-only" not in sys.argv
    if verify:
        hashes=json.loads((root/"forecasts.lock").read_text("utf8"))
        assert digest(root/"forecasts.lock")==json.loads((out/"inputs.json").read_text("utf8"))["forecasts"]
        assert set(hashes)=={f"{s}_{j}/{k}" for s in ids for j in range(3) for k in ("log.jsonl","pred.npz","paid.npz")}
        for k,v in hashes.items():assert digest(root/k)==v,k
    correction=[]
    for sid in ids:
        for rep in range(3):
            block={t:index[sid,rep,t] for t in "ACDRN"}
            c,r,n=block["C"],block["R"],block["N"]
            for role,a in block.items():
                check(a,fit=9 if role in "ACD" else 3,saved=a["kind"]=="use",from_c=a["kind"]=="use" and a["src"]=="1")
                assert float(a["best_fixed"])<=min([float(a["fixed_fit"]),*[float(a["full_"+b+"8"]) for b in FIX]])
                if int(a["from_c"]):assert c["kind"] in ("create","bank") and a["op"]==c["op"]!=""
            if verify:raw(root,sid,rep,block,correction)
            p,q=map(float,(c["prior"],c["expanded"]))
            assert q<=p<=min(float(c["oldbest"]),float(c["best_fixed"]),float(c["sysfull8"]))
            d=discovery(c,p,q);check(c,**d)
            e=float(r["main8"]);m=float(r["best_fixed"])
            get=lambda *keys:[float(r[k+"8"]) for k in keys]
            baseline=int(r["from_c"]) and passes(e,*get("no_main","cold","clear"))
            strict=baseline and passes(e,m)
            has=bool(r["force_c8"])
            assert has==(c["kind"] in ("create","bank"))
            extra=dict(available=has,old_strict=baseline,strict=strict,end_to_end=strict and passes(e,*get("independent")),
                       forced=has and passes(float(r["force_c8"]),m,*get("force_clear","cold","no_main")),
                       action_gain=passes(e,*get("random","coverage")))
            check(r,**extra)
            check(event[sid,rep],**d,**extra,shape=c["shape"],from_c=int(r["from_c"]),random_c=int(r["random_c"]),
                  coverage_c=int(r["coverage_c"]),discovers_without_fixed=int(c["discovers_without_fixed"]),
                  joint=d["confirmed"] and strict,pure=d["exclusive"] and strict,
                  strict_active=d["confirmed"] and extra["end_to_end"] and extra["action_gain"],
                  wrong=int(r["saved"])-int(r["from_c"]),unrelated=int(n["saved"]),c_on_n=int(n["from_c"]))
    scopes={"1":[0],"2":[1],"3":[2],"first_two":[0,1],"all":[0,1,2]}
    counts=read(out/"counts.csv")
    assert len(counts)==5*(len(codes)+1)
    assert {(v["panel"],v["scope"]) for v in counts}=={(a,b) for a in [codes,*codes] for b in scopes}
    for row in counts:
        reps=scopes[row["scope"]];selected=[s for s in ids if s[0] in row["panel"]]
        def intersection(k):return [s for s in selected if all(int(event[s,j][k]) for j in reps)]
        shared=sum(len({event[s,j]["shape"] for j in reps})==1 for s in intersection("confirmed"))
        check(row,n=len(selected),same_shape=shared,joint_ids=",".join(intersection("joint")))
        for k in list(events[0])[4:]:check(row,**{k:len(intersection(k))})
        if row["panel"]==codes:
            print(row["scope"],"confirmed/exclusive/strict/joint/strict_active",
                  *[row[k] for k in ("confirmed","exclusive","strict","joint","strict_active")],row["joint_ids"])
    if correction:
        print("Array check complete. Correction changes prior / expanded",*[sum(v[i]>1e-12 for v in correction) for i in [0,1]])
        print("Old -> corrected", {k:(sum(int(v[2][k]) for v in correction),sum(int(v[3][k]) for v in correction)) for k in correction[0][2]})
        print("Joint old -> corrected",*[sum(int(v[j]["confirmed"] and v[4]) for v in correction) for j in (2,3)])
    else:print("CSV-only check. No raw forecasts re-scored.")
if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run with assertions enabled.")
    cohort("primary","prospective","ijkl")
    cohort("positives","positive","pq")

