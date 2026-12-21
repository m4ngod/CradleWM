"""Reproduce the internally frozen first evaluation on a clean checkout."""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import json
import sys
import time

import numpy as np

import cwm14 as model
from lock14 import evidence

P = Path(__file__).resolve().parent


def convert(v):
    if isinstance(v,np.generic):
        return v.item()
    raise TypeError(str(type(v)))


def device(g, j, role, fn, active, source, wrong):
    rng = np.random.default_rng([14261220,g,j,role])
    x = rng.uniform(-1., 1., (464,8,3))
    noise = rng.normal(0,.35*np.sqrt(2),208)
    asked = []

    def read(i):
        assert 0 <= i < 208 and i not in asked
        asked.append(i)
        # Only the requested scalar is generated before scoring.
        return fn(x[i:i+1])[0] + noise[i]

    start = time.perf_counter()
    models, audit = model.learn(x[:192], x[192:208], read, prior_program=source,
                                wrong_program=wrong, active=active, controls=True)
    elapsed = time.perf_counter()-start
    assert len(asked)==64 and asked[-16:]==list(range(192,208))
    assert audit["requested"] == asked and sorted(asked[:48])[-1] < 192
    # All predictors are frozen before we ask for noiseless outcomes.
    pred = {k:v(x[208:]) for k,v in models.items()}
    for v in pred.values():
        assert v.shape==(256,) and np.isfinite(v).all()
    test = fn(x[208:])
    assert test.shape==(256,) and np.isfinite(test).all()
    err = {k:float(np.mean(abs(v-test))) for k,v in pred.items()}
    entry = audit["cwm"]
    if entry["accepted"]:
        fit = model.Formula.restore(json.loads(json.dumps(entry["program"],default=convert)))
        np.testing.assert_allclose(pred["cwm"],fit(x[208:]),rtol=1e-12,atol=1e-12)
    else:
        fit = None
        np.testing.assert_allclose(pred["cwm"],pred["old"],rtol=1e-12,atol=1e-12)
    audit.update(elapsed=elapsed)
    return err, audit, fit


def group(g):
    learner = evidence()
    exam = evidence(exam=True)
    from exam14 import make
    tasks = list(make(g))
    assert len(tasks)==4 and len({a for a,b,c in tasks})==4
    tasks += [("zero",lambda x:np.zeros(len(x)),None),
              ("simple",lambda x:3.5*x[:,-1,0],None)]
    records = []
    cache = {}
    for active in (True, False):
        memory = {}
        for role in (0,1):
            for j, task in enumerate(tasks):
                name, fn = task[0],task[role+1]
                if fn is None:
                    continue
                source = memory.get(j) if role else None
                wrong = memory.get((j+1)%4) if role else None
                key = (role,j)
                previous = cache.get(key)
                def comparable(a):
                    return None if a is None else a.keys
                if (previous and not previous[1]["redirect"] and
                    (comparable(source),comparable(wrong))==previous[3]):
                    err, audit, fit = previous[:3]
                    audit = dict(audit,disagreement=0.,elapsed=0.)
                else:
                    err, audit, fit = device(g,j,role,fn,active,source,wrong)
                if active:
                    cache[key] = (err,audit,fit,(comparable(source),comparable(wrong)))
                if not role and j < 4:
                    memory[j] = fit
                row = dict(group=g,mechanism=j,family=name,
                           role="control" if j>=4 else "target" if role else "source",
                           policy="active" if active else "fixed",
                           source_present=int(source is not None),
                           redirected=int(audit["redirect"]), admitted=int(audit["cwm"]["accepted"]),
                           deployed=audit["cwm"]["deployed"],
                           composite=int(audit["cwm"].get("composite",False)),
                           state=int(audit["cwm"].get("memory",False)), **err)
                records.append((row,audit))
    assert len(records)==20
    return learner,exam,records


def run(out, workers=10):
    out = Path(out)
    out.mkdir(exist_ok=False,parents=True)
    locks = (evidence(),evidence(exam=True))
    results = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(group,g):g for g in range(16)}
        for fut in as_completed(futures):
            g = futures[fut]
            a,b,records = fut.result()
            assert (a,b)==locks
            results[g] = records
            print("group",g,"done",len(results),round(time.perf_counter()-start,2),flush=True)
    records = [row for g in range(16) for row in results[g]]
    assert (evidence(),evidence(exam=True))==locks
    with (out/"scores.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0][0]))
        w.writeheader()
        w.writerows(r for r,a in records)
    with (out/"decisions.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for r,a in records:
            audit = dict(index=[r["group"],r["mechanism"],r["role"],r["policy"]],**a)
            f.write(json.dumps(audit,default=convert,allow_nan=False)+"\n")
    (out/"inputs.json").write_text(json.dumps(dict(learner=locks[0],exam=locks[1]),indent=2),
                                   encoding="utf8")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else P/"results",
        int(sys.argv[2]) if len(sys.argv)>2 else 10)
