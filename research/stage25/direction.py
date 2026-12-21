"""Additional direction check on fresh recipient histories. See DIRECTION.md."""
import run as r
from run import np,g,m,probe,P,F,REPS,N,dumps,json,sys,ProcessPoolExecutor
import csv
ARMS=['direct','mirror','maximum','active','random']
def guard():
    r.verify()
    for f,h in json.loads((P/'direction.lock').read_text('utf8')).items():assert r.sha(P/f)==h
def rng(job,role,tag):
    return np.random.default_rng([250393,ord(job[0]),*job[1:],ord(role),tag])
def test(job,role):return rng(job,role,103).uniform(-1,1,(512,8,2))
def task(job):
    name=r.label(job)+'.npz'
    with np.load(P/'private'/name,allow_pickle=False) as fp:spec=json.loads(str(fp['rules']))
    db={}
    for role,f in r.panel(*job[:2]).items():
        if role not in 'RX':continue
        gen=rng(job,role,0)
        u=gen.uniform(-1,1,(3,8,2))
        y=f(u)[0]+gen.normal(0,.06,(3,8,5))
        local,_=g.shortlist(u,y,int(rng(job,role,1).integers(0,2**31)))
        p=g.restore(u,y,local,spec['prior'])[0]
        q=m.fit(spec['proposal'],u,y)
        pools=rng(job,role,2).uniform(-1,1,(REPS,64,2,8,2))
        pools[:,:,1,-3:]=pools[:,:,0,-3:]
        eps=rng(job,role,3).normal(0,.06,(REPS,2,8,5))
        ids,ctx=probe.choose(p,q,u,y,pools,False)
        a,b,_,_,scale,div,bias=ctx
        def bound(model,own,other):
            delta=[]
            for j in range(3):
                i=np.arange(3)!=j
                pred=m.fit(model.spec,u[i],y[i]).rollout(pools.reshape(-1,8,2)).reshape(a.shape)
                delta.append(probe.err(other,pred)-probe.err(own,pred))
            return (np.mean(delta,0)-np.std(delta,0)).argmax(1)
        defend_p=bound(p,a,b)
        defend_q=bound(q,b,a)
        ids['direct'],ids['mirror']=(defend_p,defend_q) if bias>0 else (defend_q,defend_p)
        ids['maximum']=div.argmax(1)
        db[role+'diff']=ids['direct']!=ids['mirror']
        db[role+'prior']=np.full(REPS,bias)
        for arm in ARMS:
            pick=ids[arm]
            x=pools[np.arange(REPS),pick]
            obs=f(x.reshape(-1,8,2))[0].reshape(eps.shape)+eps
            db[role+arm]=probe.grade(ctx,pick,obs)['score']
        for key,model in [('p',p),('q',q)]:db[role+key]=model.rollout(test(job,role))[:,-1]
    path=P/'private'/'direction'/name
    np.savez(path,**db)
    return name,r.sha(path)
def run(workers):
    guard()
    root=P/'private'
    data=json.loads((root/'forecast.lock').read_text('utf8'))
    assert len(data)==576
    for name,h in data.items():assert r.sha(root/name)==h
    out=root/'direction'
    out.mkdir(exist_ok=True)
    assert not (out/'sealed.lock').exists()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        log={}
        for i,(name,h) in enumerate(ex.map(task,r.jobs())):
            log[name]=h
            if i%48==47:print(i+1,flush=True)
    guard()
    with (out/'sealed.lock').open('x',encoding='utf8') as f:f.write(dumps(log))
def score():
    guard()
    root=P/'private'/'direction'
    data=json.loads((root/'sealed.lock').read_text('utf8'))
    assert len(data)==576
    for name,h in data.items():assert r.sha(root/name)==h
    rows=[]
    for job in r.jobs():
        with np.load(root/(r.label(job)+'.npz'),allow_pickle=False) as fp:v=dict(fp)
        for role,f in r.panel(*job[:2]).items():
            if role in 'RX':
                truth=f(test(job,role))[0][:,-1]
                for key in ('p','q'):v[role+key]=np.abs(v[role+key]-truth).mean()
        rows.append(v)
    results={}
    contrasts=[]
    draw=np.random.default_rng(250394).integers(0,8,(30000,6,8))
    for role,letters in [('R',F),('X',F[:3])]:
        k=len(letters)
        def get(field):
            a=np.array([v[role+field] for v in rows[:k*8*N]])
            return a.reshape(k,8,N,-1)
        p,q=get('p'),get('q')
        d=p-q
        prior=get('prior')>0
        tie=np.random.default_rng(250395).random(prior.shape)
        mtx={}
        for key in ARMS+['prior','oracle']:
            vals=get(key) if key!='oracle' else np.broadcast_to(d,prior.shape)
            take=vals>0
            rank=np.lexsort((tie,vals),axis=2)[:,:,6:,:]
            quota=np.zeros_like(tie)
            np.put_along_axis(quota,rank,1,axis=2)
            assert np.all(quota.sum(2)==6)
            change=take.astype(float)-prior.astype(float)
            for label,arr in [('quota',p-d*quota),('free',p-d*take),('right',d*change>1e-12),
                              ('wrong',d*change< -1e-12),('reversed',change!=0)]:
                mtx[key+'_'+label]=arr.mean((2,3))
        mtx['disjoint']=get('diff').mean((2,3))
        mtx['coin']=((p+q)*.5).mean((2,3))
        for subset in [*letters,letters]:
            results[role+'_'+subset]={key:v[[F.index(c) for c in subset]].mean() for key,v in mtx.items()}
        for rule in ['free','quota']:
            for ctrl in ARMS[1:]:
                value=mtx[ctrl+'_'+rule]-mtx['direct_'+rule]
                boot=value[np.arange(k)[None,:,None],draw[:,:k]].mean((1,2))
                lo,hi=np.quantile(boot,[.025/16,1-.025/16])
                contrasts.append(dict(role=role,rule=rule,control=ctrl,delta=value.mean(),lower=lo,upper=hi))
    (P/'direction.json').write_text(json.dumps(dict(contrasts=contrasts,means=results),indent=2,allow_nan=False),'utf8')
if __name__=='__main__':
    if sys.argv[1]=='seal':
        names=['DIRECTION.md','direction.py','evaluate.py','protocol.lock','initial.lock','check.py']
        with (P/'direction.lock').open('x',encoding='utf8') as f:f.write(dumps({n:r.sha(P/n) for n in names}))
    elif sys.argv[1]=='score':score()
    else:run(int(sys.argv[1]))
