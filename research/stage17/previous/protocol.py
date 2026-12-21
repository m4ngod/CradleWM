"""The complete learner-facing protocol. No import of test generators or ground truth."""
import numpy as np
import json, hashlib
from cwm16 import Agent,tag,pack,key
from sysid16 import Agent as SystemID
from language15 import digest

N_DESIGNERS=4
N_REPLICATES=8
N_ENCOUNTERS=9
N_TEST=128
HORIZONS=(8,32)
SEED=16082271
ARMS=("cwm","whole","whole_or_cold","cold","fixed","no_pair","no_assembly","disabled","sysid","sysid_cold")
NEURAL=("vcd","comet","jepa")
POLICIES=("adaptive","uniform")
PARTS=("law","state","sensor")
NOISE=.06
N_BOOT=20000
PRIMARY=("vcd","comet","jepa","sysid","whole","disabled","whole_or_cold","cold")
TOL=.05
MARGIN=.10
MISFIT=.20

def fingerprint(*items):
    return hashlib.sha256(b''.join(np.asarray(v,dtype='<f8').tobytes() for v in items)).hexdigest()

def query(agent,read,seed,adaptive):
    rng=np.random.default_rng(seed)
    reset=np.stack([read(np.empty((0,2))) for _ in range(4)])
    fixed=rng.uniform(-1,1,(12,8,2))
    pool=rng.uniform(-1,1,(48,8,2))
    def trial(a):
        return np.stack([read(a[:t]) for t in range(1,9)])
    y=[trial(a) for a in fixed[:6]]
    idx=agent.plans(reset,fixed[:6],np.asarray(y),pool) if adaptive else []
    if idx:
        fixed[6:9]=pool[idx]
    y.extend(trial(a) for a in fixed[6:])
    return reset,fixed,np.stack(y),idx

def test_actions(seed):
    return [np.random.default_rng([seed,h]).uniform(-1,1,(N_TEST,h,2)) for h in HORIZONS]

def run_episode(agent,disabled,classic,read,seed,adaptive=True):
    r,u,y,idx=query(agent,read,seed,adaptive)
    tests=test_actions(seed)
    fast=None
    if agent.whole:
        def err(row):
            return np.mean([abs(row[1].predict(u[:1,:t])[0]-y[0,t-1]).mean() for t in range(1,9)])
        fast=min(agent.whole,key=err)
    w,d,controls,old=agent.update(r,u,y)
    off,debug,_,_=disabled.update(r,u,y)
    stats=classic.update(r,u,y)
    log=dict(query=idx,checksum=fingerprint(r,u,y),main=d,disabled=debug["selected"],sysid=stats,
             fast=([fast[0],key(fast[1])] if fast else []),seed=seed)
    models={"cwm":w,"disabled":off,**controls}
    predictions={}
    for h,t in zip(HORIZONS,tests):
        for arm,p in models.items():
            predictions[arm+str(h)]=p.predict(t)
        predictions["sysid"+str(h)]=classic.predict(t)
        predictions["sysid_cold"+str(h)]=classic.cold(t)
    predictions["fast8"]=(fast[1] if fast else w).predict(tests[0])
    # Isolate the pre-generation menu. These predictions can only be scored offline.
    predictions["menu8"]=np.stack([p.w.predict(tests[0]) for p in old])
    raw=json.dumps(agent.snapshot(),allow_nan=False,separators=(",",":"))
    assert digest(json.loads(raw))==d["post"]
    for p in predictions.values():
        assert np.isfinite(p).all() and p.shape[-2:]==(N_TEST,5)
    # Simulate a restart at every encounter. No model access to any test score.
    return Agent.load(raw),Agent.load(json.dumps(disabled.snapshot(),allow_nan=False)),(r,u,y),log,predictions,raw

