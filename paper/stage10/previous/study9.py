import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from engine import run
P=Path(__file__).parent.resolve()
def seal():
    files=['study9.py','synthesis.py','engine.py','plan.md','nonlinear.py','NONLINEAR.md',
        'composition/worlds.py','composition/lock.json','sealed9/worlds.py','sealed9/lock.json']
    files+=['core8/'+f.name for f in sorted((P/'core8').glob('*.py'))]
    return {s:hashlib.sha256((P/s).read_bytes()).hexdigest() for s in files}
def validate():
    assert json.loads((P/'main_lock.json').read_text())['hashes']==seal()

def trial(v,b=48,experiment=True,memory=None,policy='active'):
    x,y=v['x'],v['y']
    assert x.shape==(512,8,3) and len(np.unique(x.reshape(512,-1),axis=0))==512
    Y=y+v['noise'];seen=[];closed=[]
    def measure(i):
        assert not closed and 0<=i<192 and i not in seen and len(seen)<b
        seen.append(int(i));return float(Y[i])
    def review():
        assert not closed and len(seen)==b
        closed.append(True)
        return Y[192:208].copy()
    out,meta,retained=run(x[:192].copy(),measure,x[192:208].copy(),review,b,experiment,memory,policy)
    assert closed and meta['ids']==seen and seen[:8]==list(range(8))
    return out,meta,retained

def score(v,out):
    X=v['x'][208:];Y=v['y'][208:];rows=[]
    for arm,(f,new) in out.items():
        pred=f(X)
        assert pred.shape==(304,) and np.isfinite(pred).all()
        e=pred-Y
        mae=float(abs(e[:256]).mean())
        baseline=float(abs(Y[:256]).mean())
        if arm=='v8':inc=mae
        rows.append(dict(arm=arm,mae=mae,shift=float(abs(e[256:]).mean()),replace=int(new),
               better=int(mae<inc-1.e-9),harm=int(mae>inc+1.e-9),zero=baseline,
               recovery=int(np.linalg.norm(e[:256])<=.20*np.linalg.norm(Y[:256])) if baseline else -1))
    return rows

def group(t):
    validate()
    g,s=t
    if s=='composition':from composition.worlds import make
    else:from sealed9.worlds import make
    records=[]
    for c in make(g):
        v=c['source'] if s=='composition' else c
        result,meta,_=trial(v)
        records.append(dict(group=g,suite=s,law=c['name'],info=meta,scores=score(v,result)))
    assert len(records)==(5 if s=='composition' else 6)
    return records

def write(path,rows):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows,default=lambda x:x.item(),allow_nan=False))
    tmp.replace(path)
if __name__=='__main__':
    if sys.argv[1]=='lock':
        H=seal()
        assert H['composition/worlds.py']=='951245061cdedd29cf344268eb9eb7e29538631080bf5a58cf8590e81836ef5b'
        assert H['sealed9/worlds.py']=='1fcabfdcccc028334d235317f0e49826ca1a6c48c103194fdc7d591eea953265'
        assert H['nonlinear.py']=='7938fb957795827adb82c27716596f05a8b6118a9062ee917f511efd9fc4d7ab'
        with open(P/'main_lock.json','x') as f:json.dump(dict(hashes=H,numpy=np.__version__,time=time.time()),f,indent=2)
    else:
        validate();(P/'private').mkdir(exist_ok=True)
        jobs=[(g,s) for g in range(48) for s in ('composition','sealed9') if not (P/'private'/f'{s}_{g}.json').exists()]
        start=time.time()
        with ProcessPoolExecutor(int(sys.argv[1])) as executor:
            for (g,s),rows in zip(jobs,executor.map(group,jobs)):
                write(P/'private'/f'{s}_{g}.json',rows)
                if g%4==0:print(g,s,round(time.time()-start,1),flush=True)

