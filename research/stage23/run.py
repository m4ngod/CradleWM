"""Record complete forecasts and paid probes. Clean tests remain inaccessible to selection."""
from intervene import *
from lock import lock,CODES
def sequence(c,g):
    world=importlib.import_module('worlds.panel_'+c).make(g)
    order=[0,1,2,*np.random.default_rng([230100,ord(c),g]).permutation([3,4])]
    return [('ACDRN'[i],world[i]) for i in order]
def test(c,g,s,k,h):
    return np.random.default_rng([230102,ord(c),g,s,k,h]).uniform(-1,1,(512,h,2))
def paid(f,c,g,s,k):
    rng=np.random.default_rng([230101,ord(c),g,s,k])
    x=rng.uniform(-1,1,(12 if k<3 else 3,8,2))
    r=f(np.empty((4,0,2)))+rng.normal(0,.06,(4,5))
    return r,x,measure(f,x)+rng.normal(0,.06,(len(x),8,5))
def measure(f,x):
    return np.stack([f(x[:,:j]) for j in range(1,9)],axis=1)
def challenge(a,b,devices,seed,u):
    pool=generate_pool([230104,*seed])
    ids,x,y=witness(a,b,pool,u)
    rng=np.random.default_rng([230105,*seed])
    result={}
    for label,f in devices.items():
        eps=rng.normal(0,.06,(2,8,5))
        for name,i in ids.items():
            obs=measure(f,pool[i])+eps
            z=decision(x[i],y[i],obs)
            result[label+'_'+name]=dict(i=i,a=x[i],b=y[i],obs=obs,z=z)
    return result
class RecordLocal:
    def __init__(self):self.agent=prev.Agent()
    def update(self,*p):
        answer=self.agent.update(*p)
        _,opts,oldmenu,_=answer
        a=old.select([q for q in oldmenu if q.action in old.LOCAL])
        b=min((q for q in opts if q.action=='create'),key=lambda q:q.value)
        self.cost=min(a.score,b.value)
        return answer
def local_cost(agent,log):
    return min([float(agent.old.cost)]+[float(v) for k,v in log['values'].items()
        if k!='previous' and not k.startswith('use')])
def start(job):
    root,c,g,s=job
    path=root/(c+str(g)+'_'+str(s));path.mkdir()
    agent=Agent();agent.old=RecordLocal()
    logs=[];samples={};pred={};duo=[];pair=None
    seq=sequence(c,g)
    for k,(_,f) in enumerate(seq):
        r,u,y=paid(f,c,g,s,k)
        tag=str(k)+'_'
        samples.update({tag+'r':r,tag+'u':u,tag+'y':y})
        z,models,arms,prior,extra0=agent.train(r,u,y)
        z['cold_cost']=local_cost(agent,z)
        if k in (1,2):duo.append(arms['main'])
        if k==2:
            pair=challenge(*duo,dict(c=seq[1][1],d=f),[ord(c),g,s,2],u)
            z['pair']=pair
        if k>=3:
            independent=np.random.default_rng([230106,ord(c),g,s,k]).uniform(-1,1,(64,8,2))
            name=rival(models,z,independent)
            z['challenger']=name
            arms['challenger']=models[name]
            z['probe']=challenge(arms['main'],models[name],dict(t=f),[ord(c),g,s,k],u)
        logs.append(z)
        if k in (0,2):continue
        for h in (8,32):
            x=test(c,g,s,k,h)
            for label,m in arms.items():
                pred[tag+label+str(h)]=m.rollout(x)[:,-1]
            if h==8:
                pred[tag+'fixed_set']=np.stack([models[n].rollout(x)[:,-1] for n in FIX])
                pred[tag+'menu']=np.stack([models[n].rollout(x)[:,-1] for n in z['order']])
                if k==1:
                    pred[tag+'prior']=np.stack([m.rollout(x)[:,-1] for m in prior])
                    pred[tag+'expanded']=np.stack([m.rollout(x)[:,-1] for m in extra0])
    assert all(np.isfinite(p).all() for p in pred.values())
    (path/'decisions.jsonl').write_text(''.join(dump(q)+'\n' for q in logs),encoding='utf8',newline='\n')
    np.savez(path/'pred.npz',**pred);np.savez(path/'paid.npz',**samples)
    return path.name
def info(path):
    return [json.loads(z) for z in (path/'decisions.jsonl').read_text('utf8').splitlines()]
def gallery(root,c,g,s):
    donors={}
    for code in CODES:
        if c==code:continue
        log=info(root/(code+str(g)+'_'+str(s)))[1]
        if log['winner'] in log['choices']:donors[code]=dict(name=log['winner'],op=log['op'])
    return donors
def transfer(job):
    root,c,g,s=job;path=root/(c+str(g)+'_'+str(s))
    donors=gallery(root,c,g,s)
    logs=info(path);data=[];pred={}
    with np.load(path/'paid.npz') as db:
        for k in (3,4):
            tag=str(k)+'_'
            r,u,y=[db[tag+p] for p in 'ruy']
            assert key([r,u,y])==logs[k]['paid']
            choice={'local':logs[k]['cold_cost']}
            for code,d in donors.items():choice[code]=score_op(d['op'],r,u,y)
            name=min(choice,key=choice.get)
            rec=dict(k=k,winner=name,scores=choice,order=list(choice))
            if name!='local':
                op=donors[name]['op'];method=donors[name]['name']
                rec.update(digest=key(op),method=method)
                m=build(op,r,u,y);a,b=erase_model(m,r,u,y)
                for label,f in [('foreign',m),('clear',a),('instant',b)]:
                    pred[tag+label]=f.rollout(test(c,g,s,k,8))[:,-1]
            data.append(rec)
    (path/'gallery.json').write_text(dump(data),encoding='utf8')
    np.savez(path/'cross.npz',**pred)
def jobs(root):
    return [(root,c,g,s) for g in range(8) for c in CODES for s in range(3)]
def hashes(root):
    return {p.relative_to(root).as_posix():sha(p) for _,c,g,s in jobs(root) for p in
            [root/(c+str(g)+'_'+str(s))/f for f in ['decisions.jsonl','gallery.json','pred.npz','paid.npz','cross.npz']]}
def generate(root,n):
    stamp=lock('study');root.mkdir(exist_ok=False)
    t=time.time()
    with ProcessPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(start,jobs(root)),1):
            if not i%12:print(i,round(time.time()-t,1),flush=True)
        list(pool.map(transfer,jobs(root)))
    assert stamp==lock('study')
    m=hashes(root)
    assert len(m)==480
    (root/'forecasts.lock').write_text(dump(m),encoding='utf8')
    print('sealed',sha(root/'forecasts.lock'))
if __name__=='__main__':generate(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
