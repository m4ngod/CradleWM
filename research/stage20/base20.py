from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for k in ('TMP','TEMP'):os.environ[k]=str(P/'tmp')
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.path[:0]=[str(P/t) for t in ('legacy','src','bench')]
import numpy as np
import cwm19 as old
from engine17 import encode,digest,train,batch,Unit,replace,wire,ridge
from dataclasses import dataclass
import json
from concurrent.futures import ProcessPoolExecutor
import hashlib,time
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def sd(k):return np.random.default_rng(k)
def mae(a,b):return float(abs(a-b).mean())
def measure(dev,seed,n):
    # No common pilot between encounters. Full eight-step draws are iid.
    u=sd([*seed,33]).uniform(-1,1,(n,8,2))
    noise=sd([*seed,42]).normal(0,.06,(4+8*n,5))
    r=dev(np.empty((4,0,2)))+noise[:4]
    y=np.stack([dev(u[:,:t]) for t in range(1,9)],axis=1)+noise[4:].reshape(n,8,5)
    return r,u,y
def lag(x,h):
    # x [n,t,r] -> [n,t,h,r], current first.
    t=x.shape[1]
    return np.stack([np.pad(x[:,:t-i],((0,0),(i,0),(0,0))) for i in range(h)],axis=2)
def solve(X,Y,pen):
    return np.linalg.solve(X.T@X+np.eye(X.shape[1])*pen,X.T@Y)

