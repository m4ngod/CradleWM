"""Local prospective simulation. The controller commits its choices before scoring."""
import sys,os,json,time,importlib,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
P=Path(__file__).resolve().parent
for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
(P/'tmp').mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(P/'tmp')
import numpy as np
import learner as m,probe
from frozen import grow24 as g

N=12
REPS=16
F='abcdef'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dumps(o):return json.dumps(o,sort_keys=True,default=lambda v:v.tolist(),allow_nan=False,separators=(',',':'))
def verify():
    for key,val in json.loads((P/'protocol.lock').read_text('utf8')).items():
        assert sha(P/key)==val,key
def freeze():
    files=['PLAN.md','run.py','probe.py','learner.py','contrasts.py']
    files+=sorted(f.relative_to(P).as_posix() for sub in ('worlds','frozen') for f in (P/sub).rglob('*.py'))
    with (P/'protocol.lock').open('x',encoding='utf8') as f:f.write(dumps({key:sha(P/key) for key in files}))
def jobs():return [(c,j,l) for c in F for j in range(8) for l in range(N)]
def label(job):return '%s%d_%02d'%job
def rng(job,role,tag):return np.random.default_rng([250321,ord(job[0]),*job[1:],ord(role),tag])
def device(c,j):
    env=importlib.import_module('worlds.'+c).make(j)
    return env[0] if c in 'abc' else env
def panel(c,j):
    s=device(c,j)
    if c in 'abc':
        _,r,d=importlib.import_module('worlds.'+c).make(j)
        return dict(S=s,R=r,D=d,X=device(F[F.index(c)+3],j))
    U=np.linalg.qr(np.random.default_rng([250000,ord(c)]).normal(size=(5,5)))[0]
    def remix(u):
        y,h=s(u)
        return y@U,h
    return dict(S=s,R=remix)
def paid(f,job,role):
    r=rng(job,role,0)
    u=r.uniform(-1,1,(12 if role=='S' else 3,8,2))
    return u,f(u)[0]+r.normal(0,.06,(*u.shape[:2],5))
def num(job,role):return int(rng(job,role,1).integers(0,2**31))
def test(job,role,h):return rng(job,role,100+h).uniform(-1,1,(512,h,2))
def calibration(job):return rng(job,'S',400).uniform(-1,1,(128,8,2))
def pools(job,role):
    x=rng(job,role,2).uniform(-1,1,(REPS,64,2,8,2))
    x[:,:,1,-3:]=x[:,:,0,-3:]
    return x,rng(job,role,3).normal(0,.06,(REPS,2,8,5))
def experiment(job,role,f,p,q,u,y,db):
    pool,noise=pools(job,role)
    ids,ctx=probe.choose(p,q,u,y,pool,role=='S')
    for name,choice in ids.items():
        x=pool[np.arange(REPS),choice]
        obs=f(x.reshape(-1,8,2))[0].reshape(noise.shape)+noise
        data=probe.grade(ctx,choice,obs)
        db[role+'_'+name+'_id']=choice
        db.update({role+'_'+name+'_'+k:v for k,v in data.items()})
        if name=='active':query=(x[0],obs[0])
    if role=='S':
        for name,i in g.select(p,q,pool[0],u).items():
            assert ids[dict(active='legacy').get(name,name)][0]==i
    return query
def controls(entries,u,y):
    q=entries['proposal']
    if 'lags' in q.spec:
        entries.update(clear=q,refit=q)
    else:
        clear=replace(q,clear=True)
        np.testing.assert_allclose(clear.rollout(u),q.rollout(u.reshape(-1,1,2)).reshape(len(u),8,5),atol=1e-9)
        entries.update(clear=clear,refit=m.fit(q.spec,u,y,True))
def frozen_spec(model):return json.loads(dumps(model.spec))
def source(f,job,db):
    u,y=paid(f,job,'S')
    a,b,q,menu=m.compete(u,y,num(job,'S'))
    pool,noise=pools(job,'S')
    pool=pool[0]
    i=g.select(a,b,pool,u)['active']
    z=f(pool[i])[0]+noise[0]
    old_write=g.validate(a,b,pool[i],z)['write']
    x,obs=experiment(job,'S',f,a,q,u,y,db)
    gate=g.validate(a,q,x,obs)
    for k,v in gate.items():assert np.allclose(v,db['S_active_'+('gate' if k=='write' else k)][0])
    written=gate['write']
    spec={'prior':frozen_spec(a),'s24':frozen_spec(b if old_write else a),
          's24raw':frozen_spec(b),'proposal':frozen_spec(q)}
    # Original selection and verdict with the new proposal and original trigger.
    db['grew24']=g.digest(b.spec)!=g.digest(a.spec)
    db['grew25']=g.digest(q.spec)!=g.digest(a.spec)
    db['bounded']='ops' in q.spec
    db['oldwrite']=old_write
    full=np.concatenate([u,x]);t=np.concatenate([y,obs])
    entries={k:m.fit(v,full,t) for k,v in spec.items() if k!='s24'}
    entries['s24']=m.fit(spec['s24'],np.concatenate([u,pool[i]]),np.concatenate([y,z]))
    entries.update({'opt'+str(k):m.fit(v,full,t) for k,v in enumerate(menu)})
    if 'ops' in q.spec:
        dense=dict(q.spec,features=list(range(23)))
        entries['dense']=m.fit(dense,full,t)
    else:entries['dense']=entries['proposal']
    controls(entries,full,t)
    if 'lags' not in q.spec:
        for name,x in [('cal',calibration(job)),('hold',test(job,'S',8))]:
            h=q.states(x)[0]
            db['state_'+name]=h[:,:,-1]
            db['peak_'+name]=np.max(abs(h))
    return entries,spec,full,t

def future(f,job,role,spec,db):
    u,y=paid(f,job,role)
    local,enhanced,graph,op=m.scratch(u,y,num(job,role))
    entries=dict(cold=m.fit(local[1],u,y),scratch=m.fit(enhanced[1],u,y),
                 graph=m.fit(graph,u,y),resource=m.fit(op,u,y))
    for name,v in spec.items():
        obj=m.fit(v,u,y)
        score=m.cv(v,u,y)+.004
        entries[name]=obj
        entries['std'+name]=obj if score<local[0] else entries['cold']
        entries['adv'+name]=obj if score<enhanced[0] else entries['scratch']
        db[role+'_'+name+'_take']=score<local[0]
        db[role+'_'+name+'_newtake']=score<enhanced[0]
    q=entries['proposal']
    entries['dense']=m.fit(dict(q.spec,features=list(range(23))),u,y) if 'ops' in q.spec else q
    controls(entries,u,y)
    if role in 'RX':
        experiment(job,role,f,entries['stdprior'],q,u,y,db)
    return entries

def audit23(u,y,job,db):
    # Load old code only after the acquisition decisions. Avoid colliding module names.
    orig=sys.modules.pop('learner')
    sys.path.insert(0,str(P/'frozen/shadow'))
    import learner as a,balance23 as flows
    sys.modules['learner']=orig
    class Flow(a.Cascade):
        def features(self,u):
            h=flows.features(self.op,u,self.erase)
            return np.concatenate([np.ones_like(u[...,:1]),u,h],axis=-1)
    r=np.zeros((4,5))
    log,models,arms,prior,_=a.Agent().train(r,u,y)
    other=prior+[models[n] for n in log['choices']]
    x=test(job,'S',8)
    db['external']=np.stack([w.rollout(x)[:,-1] for w in other])
    db['flow23']=Flow(flows.propose(r,u,y),r,u,y).rollout(x)[:,-1]

def acquire(job):
    db={}
    for role,f in panel(*job[:2]).items():
        if role=='S':
            entries,spec,full,t=source(f,job,db)
            db['rules']=dumps(spec)
        else:entries=future(f,job,role,spec,db)
        for h in (8,32):
            x=test(job,role,h)
            for key,w in entries.items():
                if h==32 and key not in ('stdprior','stdproposal','stds24','proposal','prior','s24'):continue
                pred=w.rollout(x)[:,-1]
                assert pred.shape==(512,5) and np.isfinite(pred).all()
                db[role+'_err_'+key+str(h)]=pred
    audit23(full,t,job,db)
    assert all(np.isfinite(v).all() for name,v in db.items() if name!='rules')
    path=P/'private'/(label(job)+'.npz')
    np.savez(path,**db)
    return path.name,sha(path)
def main(workers):
    verify()
    path=P/'private'
    path.mkdir(exist_ok=True)
    assert not (path/'forecast.lock').exists()
    out={}
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for k,(f,h) in enumerate(executor.map(acquire,jobs())):
            out[f]=h
            if k%12==11:print(k+1,len(jobs()),round(time.perf_counter()-t,1),flush=True)
    verify()
    with (path/'forecast.lock').open('x',encoding='utf8') as f:f.write(dumps(out))
    print('Committed',len(out),sha(path/'forecast.lock'))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:main(int(sys.argv[1]))
