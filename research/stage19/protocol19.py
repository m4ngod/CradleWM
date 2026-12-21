from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for k in ('TMP','TEMP'):os.environ[k]=str(P/'tmp')
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.path[:0]=[str(P/t) for t in ('src','prior','history','worlds')]
from cwm19 import *
import agent18 as legacy
from reference18 import Reference
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,importlib
ROLES=('A','B','state','sensor','law','joint','C','D','return','cross','relative')
def order(c,g):
    rng=np.random.default_rng([197802,ord(c),g])
    return [0,1,*rng.permutation([2,3,4]).tolist(),5,6,7,*rng.permutation([8,9,10]).tolist()]
def stream(c,g):
    if c=='h':
        import panels,arch
        world=panels.make(g)
        return [world[0],*arch.make(g),*world[1:]]
    seq=importlib.import_module('panel_'+c).make(g)
    return [(ROLES[i],seq[i]) for i in order(c,g)]
def seeds(c,g,k):
    return [192380,ord(c),g,k]
def opaque(seed):
    return np.random.SeedSequence([*seed,19]).generate_state(4).tolist()
def test(c,g,k,h):
    return np.random.default_rng([*seeds(c,g,k),91,h]).uniform(-1,1,(128,h,2))
class Meter:
    def __init__(self,world,seed):
        self.world=world;self.noise=np.random.default_rng([*seed,72]).normal(0,.06,(100,5))
        self.used=0
    def __call__(self,x):
        if x is None:
            assert self.used==0
            self.used=4
            return self.world(np.empty((4,0,2)))+self.noise[:4]
        i=self.used
        assert 4<=i<=92 and x.shape==(8,2) and np.abs(x).max()<=1
        self.used+=8
        return np.stack([self.world(x[None,:j])[0] for j in range(1,9)])+self.noise[i:i+8]

