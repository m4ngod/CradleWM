"""Frozen simulation runner for Stage 24. Forecasts and records first, then score."""
import sys,os,time,hashlib,json,importlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
P=Path(__file__).resolve().parent
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
(P/'tmp').mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(P/'tmp')
import numpy as np
import grow24 as g,baselines24 as bas
FAMS='abc'
ROLES='SRDX'
def dumps(y):
    return json.dumps(y,sort_keys=True,allow_nan=False,default=lambda v:v.tolist(),separators=(',',':'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def seal(name,paths):
    ref=P/(name+'.lock')
    d={k:sha(P/k) for k in paths}
    with ref.open('x',encoding='utf8',newline='\n') as f:f.write(dumps(d))
def verify(name):
    d=json.loads((P/(name+'.lock')).read_text('utf8'))
    for f,v in d.items():assert sha(P/f)==v,f
def check():
    verify('design')
    verify('study')
def env(c,j):
    return importlib.import_module('worlds.'+c).make(j)
def panel(c,j):
    return [*env(c,j),env(FAMS[(FAMS.index(c)+1)%3],j)[0]]
def rng(seed,tag):
    return np.random.default_rng([240100,*seed,tag])
def test(seed,k,h):
    return rng(seed,100*k+h+500).uniform(-1.,1.,(512,h,2))
def calibrate(seed):
    return rng(seed,400).uniform(-1.,1.,(128,8,2))
def paid(f,seed,k):
    r=rng(seed,10*k+1)
    u=r.uniform(-1.,1.,(12 if k==0 else 3,8,2))
    return u,f(u)[0]+r.normal(0,.06,(*u.shape[:2],5))
def idnum(seed,k):
    return int(rng(seed,k+140).integers(0,2**31))
def measure(seed,pilot,f):
    u,y=pilot
    t=time.perf_counter()
    a,b,menu,log=g.prepare(u,y,idnum(seed,0))
    pool=rng(seed,2).uniform(-1,1,(64,2,8,2))
    pool[:,1,-3:]=pool[:,0,-3:]
    q=g.select(a,b,pool,u)
    noise=rng(seed,3).normal(0,.06,(2,8,5))
    records={'before':a.spec,'blind':b.spec}
    log['policy']={}
    for name,i in q.items():
        x=pool[i]
        yp=f(x)[0]+noise
        rule=g.validate(a,b,x,yp)
        records[name]=b.spec if rule['write'] else a.spec
        log['policy'][name]=dict(index=i,record=g.digest(records[name]),**rule)
        if name=='active':
            allu=np.concatenate((u,x))
            ally=np.concatenate((y,yp))
    # Serialize a record, never a live model or a reference to the source fit.
    records=json.loads(dumps(records))
    entries={name:g.fit(spec,allu,ally) for name,spec in records.items()}
    entries.update({'opt'+str(i):g.fit(s,allu,ally) for i,s in enumerate(menu)})
    log['compute']=time.perf_counter()-t
    return entries,records,log,allu,ally
def future(seed,k,u,y,records):
    t=time.perf_counter()
    num=idnum(seed,k)
    local,opts=g.shortlist(u,y,num)
    log={'cold_cv':local[0],'cold':local[1],'choices':{}}
    entries={'cold':g.fit(local[1],u,y)}
    for name,spec in records.items():
        m,taken,v=g.restore(u,y,local,spec)
        entries[name]=m
        assert not taken or g.digest(m.spec)==g.digest(spec)
        log['choices'][name]=dict(taken=bool(taken),cv=v,used=g.digest(m.spec))
    log['compute']=time.perf_counter()-t
    forced=opts[1][1] if len(opts)>1 else g.construct(u,y,num)[0]
    entries['forced']=g.fit(forced,u,y)
    return entries,log
def control(entries,u,y):
    m=entries['active']
    if 'nodes' in m.spec:
        clear=replace(m,clear=True)
        np.testing.assert_allclose(clear.rollout(u),m.rollout(u.reshape(-1,1,2)).reshape(len(u),8,5),atol=1e-10)
        entries.update(clear=clear,refit=g.fit(m.spec,u,y,True))
    else:entries.update(clear=m,refit=m)
def histories(path,k,seed,entries,store,records):
    for h in (8,32):
        x=test(seed,k,h)
        for name,m in entries.items():
            if h==32 and name.startswith("opt"):continue
            out=m.rollout(x)[:,-1]
            assert out.shape==(512,5) and np.isfinite(out).all()
            store[f'{k}_{name}_{h}']=out
        for a,b in [('active','random'),('active','cover'),('active','before'),('active','blind')]:
            if records[a]==records[b]:assert np.array_equal(store[f'{k}_{a}_{h}'],store[f'{k}_{b}_{h}'])
    if k==0 and 'nodes' in entries['active'].spec:
        for name,x in [('cal',calibrate(seed)),('held',test(seed,k,8))]:
            states=entries['active'].states(x)[0]
            store['state_'+name]=states[:,:,-1]
            store['max_'+name]=np.max(abs(states))
def shadow(u,y,seed,store):
    # Audit after every controller has committed to its predictions.
    sys.path.insert(0,str(P/'shadow'))
    import learner as a,balance23 as flows
    class Flow(a.Cascade):
        def features(self,u):
            h=flows.features(self.op,u,self.erase)
            return np.concatenate([np.ones_like(u[...,:1]),u,h],axis=-1)
    r=np.zeros((4,5))
    log,models,arms,prior,extra=a.Agent().train(r,u,y)
    allfits=prior+[models[n] for n in log['choices']]
    z=Flow(flows.propose(r,u,y),r,u,y)
    x=test(seed,0,8)
    store['external']=np.stack([m.rollout(x)[:,-1] for m in allfits])
    store['manual']=z.rollout(x)[:,-1]
    store['previous']=arms['main'].rollout(x)[:,-1]
    assert all(np.isfinite(s).all() for s in store.values())
    return len(allfits)
def run(job):
    folder,c,j,l=job
    name=c+str(j)+'_'+str(l)
    devices=panel(c,j)
    seed=[ord(c),j,l]
    store={};meta=dict(seed=seed);source=None
    for k,(role,f) in enumerate(zip(ROLES,devices)):
        u,y=paid(f,seed,k)
        if k==0:
            models,records,log,u,y=measure(seed,(u,y),f)
            meta['records']=records
            su,sy=u.copy(),y.copy()
        else:models,log=future(seed,k,u,y,records)
        control(models,u,y)
        store[f'inputs{k}']=u
        store[f'readings{k}']=y
        t=time.perf_counter()
        num=idnum(seed,k+10)
        if not k:
            source=bas.fit(u,y,num)
            bank=source
        else:
            bank=bas.transfer(source,u,y,num)
        log['base_time']=time.perf_counter()-t
        log['base_methods']={n:(m.choice,m.cv) for n,m in bank.items()}
        models.update(bank)
        histories(folder,k,seed,models,store,records)
        meta[role]=log
    meta['external_n']=shadow(su,sy,seed,store)
    path=folder/(name+'.npz')
    np.savez(path,**store)
    meta['forecast_hash']=sha(path)
    (folder/(name+'.json')).write_text(dumps(meta),encoding='utf8')
    return name
def jobs(path):
    return [(path,c,j,l) for l in range(3) for j in range(8) for c in FAMS]
def freeze(path):
    check()
    manifest={}
    for _,c,j,l in jobs(path):
        p=path/(c+str(j)+'_'+str(l)+'.json')
        assert json.loads(p.read_text('utf8'))['forecast_hash']==sha(p.with_suffix('.npz'))
        manifest[p.name]=sha(p)
    with (path/'forecast.lock').open('x',encoding='utf8') as f:f.write(dumps(manifest))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    check()
    root=P/sys.argv[1];root.mkdir(exist_ok=False,parents=True)
    count=int(sys.argv[2])
    start=time.perf_counter()
    with ProcessPoolExecutor(count) as workers:
        for i,name in enumerate(workers.map(run,jobs(root))):
            print(i+1,name,round(time.perf_counter()-start,1),flush=True)
    freeze(root)
    print('Committed 72 acquisitions',sha(root/'forecast.lock'))
