"""Sealed acquisition and offline baseline replay. No forecasting error is computed here."""
from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
for k in ('TEMP','TMP','TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR'):
    (P/'tmp').mkdir(exist_ok=True)
    os.environ[k]=str(P/'tmp')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.path[:0]=[str(P/'src'),str(P/'previous')]
import json,hashlib,time,importlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from protocol import *
from freeze import verify

def pytype(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    raise ValueError(type(v))

def dump(path,rows):
    with path.open('x',encoding='utf8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,allow_nan=False,separators=(',',':'),default=pytype)+'\n')

def sequence(code,g):
    sys.path.insert(0,str(P/'worlds'))
    # Designer returns anonymous simulator callables. Metadata for attribution
    # and reference scores is consumed in a separate process after inference.
    seq=importlib.import_module("panel_"+code).make(g)
    assert len(seq)==9 and all(callable(cb) for cb in seq)
    return seq

from agent17 import Bank,Problem,plans,ANCHOR,Unit,choose,encode,digest,structure
MODES=['value','fifo','lru','diverse','plain','off']
EXTRA=['cold','whole','either','no_cross','no_join','no_new','no_patch','no_graft','fast','drop','ablate','legacy','sysid','sysid_cold']
ARMS=MODES+EXTRA
MASTER=17082026

def acquire(dev,prior,seed,n,mode):
    rng=np.random.default_rng(seed)
    u=rng.uniform(-1,1,(12,8,2))
    u[:3]=ANCHOR
    pool=rng.uniform(-1,1,(48,8,2))
    eps=np.random.default_rng(n).normal(0,.06,(100,5))
    reset=dev(np.empty((4,0,2)))+eps[:4]
    def trial(lo,hi):
        z=np.stack([dev(u[lo:hi,:t]) for t in range(1,9)],axis=1)
        return z+eps[4:].reshape(12,8,5)[lo:hi]
    first=trial(0,6)
    ids=plans(prior,reset,u[:6],first,pool) if mode=='adaptive' else []
    if ids:u[6:9]=pool[ids]
    return reset,u,np.concatenate([first,trial(6,12)]),ids

def generate(args):
    code,g,policy,root=args
    out=root/policy/(code+str(g))
    out.mkdir(parents=True,exist_ok=False)
    series=sequence(code,g)
    rng=np.random.default_rng([MASTER,ord(code),g])
    banks={b:Bank(b) for b in MODES}
    legacy=Agent()
    classic=SystemID(34)
    observations=[];logs=[];snapshots=[]
    for k,dev in enumerate(series):
        seed,n=rng.integers(0,2**61,2).tolist()
        prior=banks['value'].rows
        r,u,y,ids=acquire(dev,prior,seed,n,policy)
        checksum=fingerprint(r,u,y)
        observations.append((r,u,y))
        early=-1
        if prior:
            early=min(prior,key=lambda v:np.abs(np.asarray(v['pilot'])[0]-y[0]).mean())['i']
        task=Problem(r,u,y)
        models={};choices={};menus={}
        for name,bank in banks.items():
            p,options,evict=bank.step(task)
            choices[name]=dict(choice=p.meta(),eviction=evict,slots=[b['i'] for b in bank.rows],
                bytes=len(encode(bank.rows)),after=digest(bank.rows))
            menus[name]=options
            models[name]=p.m
        opts=menus['value'];who=choices['value']['choice']
        cold=choose(task.fresh)
        old=[p for p in opts if p.how=='keep']
        whole=min(old,key=lambda p:p.risk) if old else cold
        pre=[p for p in opts if p.how not in ('program','patch')]
        ctrl=dict(cold=cold,whole=whole,either=choose(old+[cold]),no_new=choose(pre),
            fast=next((p for p in old if p.par[0]==early),cold))
        for action in ['cross','join','patch','graft']:
            ctrl['no_'+action]=choose([p for p in opts if p.how!=action])
        models.update({i:q.m for i,q in ctrl.items()})
        wm=models['value']
        models['ablate']=wm
        models['drop']=wm
        if wm.ex:
            models['drop']=wm.remove(len(wm.ex)-1)
            for i in reversed(range(len(wm.ex))):models['ablate']=models['ablate'].remove(i)
        legacy_w,di,_,_=legacy.update(r,u,y)
        legacy=Agent.load(json.dumps(legacy.snapshot(),allow_nan=False))
        stat=classic.update(r,u,y)
        assert checksum==fingerprint(r,u,y)
        special=pre+[p for p in opts if p.how in ('program','patch')]
        pred={}
        clipping={}
        for h,t in zip(HORIZONS,test_actions(seed)):
            for arm,m in models.items():
                z,count=m.rollout(t,True)
                pred[arm+str(h)]=z[:,-1]
                clipping[arm+str(h)]=count
            pred['legacy'+str(h)]=legacy_w.predict(t)
            pred['sysid'+str(h)]=classic.predict(t)
            pred['sysid_cold'+str(h)]=classic.cold(t)
            if h==8:
                pred['shortlist']=np.stack([p.m.rollout(t)[:,-1] for p in special])
        assert all(np.isfinite(v).all() and v.shape[-2:]==(128,5) for v in pred.values())
        np.savez(out/('forecasts%d.npz'%k),**pred)
        snapshots.append({name:b.rows for name,b in banks.items()})
        logs.append(dict(query=ids,seed=seed,noise_seed=n,checksum=checksum,early=early,
           choices=choices,model=wm.export(),legacy=di['selected'],system=stat,clipped=clipping,
           alternatives={a:v.meta() for a,v in ctrl.items()},nprior=len(pre),
           proposals=[dict(info=p.meta(),program=p.m.ex) for p in special]))
    reset,u,y=map(np.stack,zip(*observations))
    np.savez(out/'traces.npz',reset=reset,u=u,y=y)
    dump(out/'decisions.jsonl',logs)
    dump(out/'snapshots.jsonl',snapshots)
    (out/'ready').write_text("9\n")
    return code,g,policy

def neural(args):
    code,g,policy,root=args
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=root/policy/(code+str(g))
    while not (out/'ready').exists():
        if (root/'failed').exists() or time.time()-START>1800:
            raise RuntimeError('Acquisition did not finish')
        time.sleep(.4)
    with np.load(out/'traces.npz') as z:
        obs=list(zip(z['reset'],z['u'],z['y']))
    decisions=[json.loads(l) for l in (out/'decisions.jsonl').read_text().splitlines()]
    assert len(obs)==len(decisions)==N_ENCOUNTERS
    for arm in NEURAL:
        seed=int(np.random.default_rng([SEED,ord(code),g,54]).integers(0,2**30))
        torch.manual_seed(seed);np.random.seed(seed)
        model=importlib.import_module(arm+'16').Agent(seed)
        data={};traces=[]
        for k,((r,u,y),d) in enumerate(zip(obs,decisions)):
            checksum=fingerprint(r,u,y)
            assert checksum==d['checksum']
            summary=model.update(r.copy(),u.copy(),y.copy())
            assert fingerprint(r,u,y)==checksum
            traces.append(dict(epoch=k,checksum=checksum,details=summary))
            for h,x in zip(HORIZONS,test_actions(d["seed"])):
                z=np.asarray(model.predict(x.copy()))
                assert z.shape==(N_TEST,5) and np.isfinite(z).all()
                data['e%d_%d'%(k,h)]=z.copy()
        np.savez(out/(arm+'.npz'),**data)
        dump(out/(arm+'.jsonl'),traces)
    (out/'done').write_text("9\n")
    return (code,g,policy)

START=time.time()
def main():
    mode=sys.argv[1]
    assert mode in ('generate','neural') and __debug__
    verify(True)
    dest=Path(sys.argv[2]).resolve()
    dest.mkdir(exist_ok=True,parents=True)
    tasks=[(code,g,policy,dest) for policy in POLICIES for g in range(N_REPLICATES) for code in 'abcd']
    if '--small' in sys.argv:tasks=tasks[:2]
    try:
        with ProcessPoolExecutor(max_workers=int(sys.argv[3])) as pool:
            work=[pool.submit(generate if mode=='generate' else neural,t) for t in tasks]
            for i,fut in enumerate(as_completed(work)):
                result=fut.result()
                if (i+1)%4==0 or i+1==len(tasks):
                    print(mode,i+1,'/',len(tasks),round(time.time()-START,1),flush=True)
    except BaseException:
        (dest/'failed').write_text(mode)
        raise
    verify(True)
    print(mode,"DONE",flush=True)
if __name__=='__main__':main()



