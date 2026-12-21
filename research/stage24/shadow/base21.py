from pathlib import Path
import os,sys,hashlib,json,csv,time,importlib
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for key0 in ['TMP','TEMP']:os.environ[key0]=str(P/'tmp')
for key0 in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key0]='1'
sys.path[:0]=[str(P/'src'),str(P/'legacy')]
from induce import *
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
def read(p):
    with Path(p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(p,x):
    with Path(p).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in x for k in row)),lineterminator='\n')
        w.writeheader();w.writerows(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mae(a,b):return float(np.mean(abs(a-b)))
def risk(p,y):return .58*mae(p,y)+.42*mae(p[:,-1],y[:,-1])
def line(z):return .2*max(.1,float(np.mean((z-z.mean(0))**2)**.5))
def win(e,*scores):
    b=min(scores)
    return int(e<=min(.9*b,b-.05))
