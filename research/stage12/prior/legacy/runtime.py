"""Common observation contracts and the frozen stage-nine predictor."""
import os,sys,json,hashlib,time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'previous'))
from study9 import np,write
from engine import old,acquire,duel,submit,discover,diagnose,zero
from reuse import decode,tuplify
from operators import Op,expand
from synthesis import formula,unary,evaluate
from learner import SD,geometry,shrink
@lru_cache(None)
def memory9():
    bank=json.loads((P/'previous/out/operators.json').read_text())
    return [Op(decode({'type':'formula','parts':r['parts']}),tuple(r['order']),r['mu'],r['sd'],r['votes'])
        for r in bank['operators']]
def legacy(pool,ids,y):
    initial=old(pool,ids,y)
    need,_,res,_=diagnose(pool,ids,y)
    programs={}
    if need:
        programs['expr']=discover(pool[ids],y,res,initial.q)[0]
        programs['compose']=expand(pool[ids],y,memory9())[0]
    return initial.candidates,programs
def check_prefix(pool,ids,y):
    cut=len(y)-max(6,len(y)//4)
    prev,other=legacy(pool,ids[:cut],y[:cut])
    preds={'keep':zero,**prev,**other}
    x=pool[ids[cut:]]
    errors={k:float(np.mean((f(x)-y[cut:])**2)**.5) for k,f in preds.items()}
    best=min(errors,key=errors.get)
    return bool(errors[best]>max(1.75*SD,.15*np.linalg.norm(y[cut:])/np.sqrt(len(y)-cut))),best,errors[best]
def finish(oldarms,pre,rx,read):
    extras={'expr':pre['expr']} if 'expr' in pre else {}
    q=pre['compose'](rx) if pre else None
    box=[]
    def reveal():
        assert not box
        box.append(read());return box[0]
    selected,_=submit(oldarms,extras,rx,reveal)
    f=selected.get('expr',selected['v8'])[0]
    if pre and duel(q,f(rx),box[0]):f=pre['compose']
    return f,box[0]
def expose(d,n):
    A=d['x']; y=d['y']+d['noise']
    assert A.shape==(512,8,3) and len(np.unique(A.reshape(len(A),-1),axis=0))==512
    ids=[];done=[]
    def observe(i):
        assert not done and 0<=i<192 and i not in ids and len(ids)<n
        ids.append(int(i));return float(y[i])
    def review():
        assert len(ids)==n and not done
        done.append(True);return y[192:208].copy()
    return A[:192].copy(),observe,A[192:208].copy(),review,ids,done
def dump(n,rows):
    import csv
    with (P/'out'/n).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(files):
    return {str(s):hashlib.sha256((P/s).read_bytes()).hexdigest() for s in files}
def freeze(name,items):
    with (P/name).open('x',encoding='utf8') as f:
        json.dump(dict(hashes=items,python=sys.version,numpy=np.__version__,time=time.time()),f,indent=2)
def verify(name,items):
    if not __debug__:raise RuntimeError('Remove -O')
    assert json.loads((P/name).read_text())['hashes']==items,name
def boot(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),20000)/n
def ci(B,v,m=1):
    lo,hi=np.quantile(B@v,[.025/m,1-.025/m])
    return [round(float(x),9) for x in [v.mean(),lo,hi]]
