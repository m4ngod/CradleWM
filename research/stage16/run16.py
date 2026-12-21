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
sys.path.insert(0,str(P/'src'))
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

def generate(args):
    code,g,policy,root=args
    out=root/policy/(code+str(g))
    out.mkdir(parents=True,exist_ok=False)
    series=sequence(code,g)
    rng=np.random.default_rng([SEED,ord(code),g])
    agent,off,classic=Agent(),Agent(edit=False),SystemID(34)
    observations=[];logs=[];snapshots=[]
    for k,dev in enumerate(series):
        seed,n=rng.integers(0,2**61,2).tolist()
        noisy=np.random.default_rng(n).normal(0,NOISE,(100,5))
        used=0
        def read(word):
            nonlocal used
            assert used<100 and word.shape[1]==2 and len(word)<=8
            got=dev(word[None])
            assert got.shape==(1,5) and np.isfinite(got).all()
            ans=got[0]+noisy[used]
            used+=1
            return ans
        agent,off,obs,log,pred,archive=run_episode(agent,off,classic,read,seed,policy=="adaptive")
        assert used==100
        observations.append(obs)
        log['noise_seed']=n
        logs.append(log);snapshots.append(json.loads(archive))
        np.savez(out/('forecasts%d.npz'%k),**pred)
    reset,u,y=map(np.stack,zip(*observations))
    np.savez(out/'traces.npz',reset=reset,u=u,y=y)
    dump(out/'decisions.jsonl',logs)
    dump(out/'snapshots.jsonl',snapshots)
    (out/'ready').write_text("9\n")
    return (code,g,policy)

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

