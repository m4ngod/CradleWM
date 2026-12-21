"""Observation-capped continuous protocol. Evaluation outcomes are never computed here."""
from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for k in ['TEMP','TMP']:os.environ[k]=str(P/'tmp')
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.path[:0]=[str(P/t) for t in ('src','prior','worlds')]
from agent18 import *
from agent17 import Bank as Prior,Problem
from reference18 import Reference
from freeze import verify,sha
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,importlib
POLICIES=('few','auto','full','six','unpaired')
SEED=1812526
ROLES=('A','B','state','sensor','law','joint','hard','decoy','return','cross','related')
ARMS=('cwm','static','cold','whole','either','no_cross','no_reuse','no_invent','frozen_menu',
      'no_register','erase','sysid','sysid_cold')

def order(c,g):
    rng=np.random.default_rng([183734,ord(c),g])
    return [0,1,*rng.permutation([2,3,4]).tolist(),5,6,7,*rng.permutation([8,9,10]).tolist()]

def seed_for(c,g,k):
    return [SEED,ord(c),g,k]

def tests(c,g,k,h):
    return np.random.default_rng([*seed_for(c,g,k),2,h]).uniform(-1,1,(128,h,2))

def sequence(c,g):
    return importlib.import_module('panel_'+c).make(g)

def schedule(c,g,k,policy):
    seed=seed_for(c,g,k)
    u=np.random.default_rng([*seed,0]).uniform(-1,1,(12,8,2))
    if policy!='unpaired' or k<2:u[:3]=PILOTS
    cap=12 if k<2 else dict(auto=12,full=12,few=3,six=6,unpaired=3)[policy]
    eps=np.random.default_rng([*seed,1]).normal(0,.06,(100,5))
    return u,eps,cap,policy=='auto' and k>=2

class Meter:
    def __init__(self,f,noise,cap):
        self.used=0;self.f=f;self.noise=noise;self.cap=cap
    def __call__(self,u):
        if u is None:
            assert self.used==0
            self.used=4
            return self.f(np.empty((4,0,2)))+self.noise[:4]
        assert 4<=self.used<4+8*self.cap and u.shape==(8,2)
        x=self.used
        self.used+=8
        return np.stack([self.f(u[None,:i])[0] for i in range(1,9)])+self.noise[x:x+8]

def run(job):
    root,pol,c,g=job
    dest=root/pol/(c+str(g))
    dest.mkdir(exist_ok=False,parents=True)
    env=sequence(c,g)
    agent,static,ref=Agent(),Agent('static'),Reference()
    prior=Prior()
    logs=[];states=[];arrays={};forecasts={}
    for k,idx in enumerate(order(c,g)):
        actions,eps,cap,adaptive=schedule(c,g,k,pol)
        meter=Meter(env[idx],eps,cap)
        prev=digest(agent.record())
        case,reason,events=acquire(agent,meter,actions,cap,adaptive)
        r,u,y=case.r,case.u,case.y
        assert meter.used==4+len(u)*8<=100
        check=digest([r,u,y])
        arrays.update({str(k)+a:t for a,t in zip('ruy',(r,u,y))})
        main,opts,added=agent.update(case)
        fixed,_,_=static.update(case)
        ctrl=controls(opts)
        boxes={'cwm':main.m,'static':fixed.m,**{name:p.m for name,p in ctrl.items()}}
        syslog=ref.update(r,u,y)
        if pol=='full':
            old,_,_=prior.step(Problem(r,u,y))
            boxes['legacy']=Box(old.m)
        assert digest([r,u,y])==check
        packet=encode(agent.record());state=encode(static.record())
        states.append(json.loads(packet))
        agent=Agent.restore(packet);static=Agent.restore(state)
        assert digest(agent.record())==digest(states[-1])
        # No prediction is an input to a future decision.
        meta=dict(n=len(u),paid=meter.used,why=reason,checks=events,checksum=check,
                  before=prev,after=digest(agent.record()),proposal=main.info(),
                  model=main.m.record(),alternative={b:t.info() for b,t in ctrl.items()},
                  fixed=fixed.info(),system=syslog,generated=case.grow,
                  added=added,proposals=[q.info() for q in opts])
        logs.append(meta)
        for h in (8,32):
            t=tests(c,g,k,h)
            out={name:m.rollout(t)[:,-1] for name,m in boxes.items()}
            out['sysid']=ref.predict(t);out['sysid_cold']=ref.cold(t)
            out['no_register']=main.m.rollout(t,True)[:,-1]
            out['erase']=main.m.base.rollout(t)[:,-1]
            assert all(np.isfinite(z).all() and z.shape==(128,5) for z in out.values())
            forecasts.update({str(k)+'_'+a+str(h):b for a,b in out.items()})
            if h==8:
                menu=np.stack([q.m.rollout(t)[:,-1] for q in opts])
                assert np.isfinite(menu).all()
                forecasts[str(k)+'_menu']=menu
    for name,records in [('memory',states),('log',logs)]:
        with (dest/(name+'.jsonl')).open('x',encoding='utf8',newline='\n') as f:
            for s in records:f.write(encode(s)+'\n')
    np.savez(dest/'obs.npz',**arrays)
    np.savez(dest/'pred.npz',**forecasts)
    (dest/'complete').write_text('11')
    return str(dest)

if __name__=='__main__':
    verify(True)
    base=Path(sys.argv[1]).resolve()
    base.mkdir(exist_ok=False,parents=True)
    jobs=[(base,p,c,g) for g in range(8) for p in POLICIES for c in 'abcd']
    start=time.time()
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        futures=[pool.submit(run,t) for t in jobs]
        for j,f in enumerate(as_completed(futures),1):
            f.result()
            if j%10==0:print(j,len(jobs),round(time.time()-start,2),flush=True)
    verify(True)

