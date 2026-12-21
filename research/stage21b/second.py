"""Separate refit study. Development ijkl and untouched mn are reported separately."""
from refit_agent import *
from seal2 import check
CODES='ijklmn'
def systems(c,g):
    devices=importlib.import_module('worlds.panel_'+c).make(g)
    order=[0,1,2,*np.random.default_rng([211600,ord(c),g]).permutation([3,4])]
    return [('ACDRN'[i],devices[i]) for i in order]
def tests(c,g,s,k,h):
    return np.random.default_rng([211602,ord(c),g,s,k,h]).uniform(-1,1,(512,h,2))
def cohort(root):
    return [(root,c,g,s) for g in range(8) for c in CODES for s in range(3)]
def collect(job):
    root,c,g,s=job
    path=root/(c+str(g)+'_'+str(s));path.mkdir()
    agent=Refit();logs=[];arrays={};paid={}
    for k,(_,device) in enumerate(systems(c,g)):
        rng=np.random.default_rng([211601,ord(c),g,s,k])
        x=rng.uniform(-1,1,(12 if k<3 else 3,8,2))
        r=device(np.empty((4,0,2)))+rng.normal(0,.06,(4,5))
        def readout(x):
            return np.stack([device(x[:,:step]) for step in range(1,9)],axis=1)
        y=readout(x)+rng.normal(0,.06,(len(x),8,5))
        obs=dict(r=r,u=x,y=y)
        stage={}
        if k>=3:
            pool=rng.uniform(-1,1,(64,8,2));eps=rng.normal(0,.06,(3,8,5))
            obs['pool']=pool
            ix=dict(active=sample(r,x,y,agent.library,pool),random=[0,1,2],coverage=coverage(x,pool))
            for mode in ['random','coverage','active']:
                assert len(set(ix[mode]))==3
                ext=pool[ix[mode]]
                label=readout(ext)+eps
                obs[mode]=label
                xx=np.concatenate([x,ext]);yy=np.concatenate([y,label])
                if mode=='active':x,y=xx,yy
                else:
                    alt=deepcopy(agent)
                    ctrls,branch,*_=alt.train(r,xx,yy)
                    stage[mode]=(ctrls['main'],branch)
        controls,log,prior,extra,fixed=agent.train(r,x,y)
        if k>=3:
            log['ids']=ix;log['counterfactual']={tag:d for tag,(_,d) in stage.items()}
            controls.update({tag:m for tag,(m,_) in stage.items()})
        log['measurements']=key(obs)
        log['fit']=key([r,x,y])
        if log['op']:log['model']=controls['main'].__dict__
        paid.update({str(k)+'_'+a:b for a,b in obs.items()})
        logs.append(log)
        if k in [0,2]:continue
        if k==1:prior.append(identify(x,y,r))
        for h in (8,32):
            t=tests(c,g,s,k,h)
            tag=str(k)+'_'
            for name,m in controls.items():arrays[tag+name+str(h)]=m.rollout(t)[:,-1]
            if h==8:
                arrays[tag+'fixed_set']=np.stack([m.rollout(t)[:,-1] for m in fixed])
                if k==1:
                    arrays[tag+'prior']=np.stack([m.rollout(t)[:,-1] for m in prior])
                    arrays[tag+'extra']=np.stack([m.rollout(t)[:,-1] for m in extra])
    assert all(np.isfinite(q).all() for q in arrays.values())
    np.savez(path/'pred.npz',**arrays);np.savez(path/'paid.npz',**paid)
    (path/'log.jsonl').write_text(''.join(dump(z)+'\n' for z in logs),encoding='utf8',newline='\n')
    return path.name

def seals(root):
    return {p.relative_to(root).as_posix():sha(p) for _,c,g,s in cohort(root)
            for p in [root/(c+str(g)+'_'+str(s))/name for name in ['paid.npz','pred.npz','log.jsonl']]}
def ensure(root):
    assert seals(root)==json.loads((root/'forecasts.lock').read_text('utf8'))
def fit_all(root,n):
    stamp=check()
    root.mkdir(exist_ok=False)
    t=time.time()
    with ProcessPoolExecutor(n) as pool:
        for j,_ in enumerate(pool.map(collect,cohort(root)),1):
            if not j%12:print('refit',j,round(time.time()-t,1),flush=True)
    assert check()==stamp
    (root/'forecasts.lock').write_text(dump(seals(root)),encoding='utf8')

def score_one(job):
    root,c,g,s=job
    sid=c+str(g);path=root/(sid+'_'+str(s))
    logs=[json.loads(z) for z in (path/'log.jsonl').read_text('utf8').splitlines()]
    known=set();memory=[];rows=[]
    with np.load(path/'pred.npz') as db,np.load(path/'paid.npz') as samples:
        for k,(role,dev) in enumerate(systems(c,g)):
            z=logs[k];assert z['k']==k
            prefix=str(k)+'_'
            paid={n[2:]:samples[n] for n in samples.files if n.startswith(prefix)}
            assert key(paid)==z['measurements']
            r,u,y=[paid[t] for t in ('r','u','y')]
            if k>=3:
                u=np.concatenate([u,paid['pool'][z['ids']['active']]])
                y=np.concatenate([y,paid['active']])
                for branch in z['counterfactual'].values():
                    assert min(branch['order'],key=branch['scores'].get)==branch['winner']
            assert key([r,u,y])==z['fit']
            assert len(u)==(12 if k<3 else 6)
            who=min(z['order'],key=z['scores'].get)
            assert who==z['winner']
            assert set(z['shapes'])==set(z['proposed'])
            for n,op in z['proposed'].items():assert shape(op)==z['shapes'][n]
            assert z['created']==(who in z['shapes'])
            novel=z['created'] and shape(z['op']) not in known
            assert novel==z['novel']
            known.update(z['shapes'].values())
            if z['created']:
                assert z['proposed'][who]==z['op']
                memory=(memory+[[k,key(z['op'])]])[-4:]
            if z['src']>=0:
                assert [z['src'],key(z['op'])] in memory and z['src']<k
                assert z['op']==logs[z['src']]['op']
            assert z['memory']==memory
            if k in (0,2):continue
            arr={n[2:]:db[n] for n in db.files if n.startswith(prefix)}
            row=dict(stream=sid,panel=c,rep=s,role=role,k=k,name=who,source=z['src'],
                     op=key(z['op']) if z['op'] else '',shape=shape(z['op']) if z['op'] else '',
                     novel=int(novel),created=int(z['created']),reuse=int(z['src']>=0),
                     from_c=int(z['src']==1))
            for h in (32,8):
                t=tests(c,g,s,k,h);v=dev(t)
                assert v.shape==(512,5) and np.isfinite(v).all()
                for n,q in arr.items():
                    if n.endswith(str(h)):row[n]=mae(q,v)
                if z['op']:
                    m=Model(z['op'],r,u,y)
                    assert key(m.__dict__)==key(z['model'])
                    np.testing.assert_allclose(m.rollout(t)[:,-1],arr['main'+str(h)],atol=1.e-9)
            e=row['main8'];L=line(v)
            best=lambda name:float(np.abs(arr[name]-v).mean((1,2)).min())
            f=best('fixed_set')
            row.update(threshold=L,best_fixed=f)
            if role=='C':
                a=best('prior');b=best('extra')
                assert a<=min(f,row['stage218'])+1.e-10
                row.update(prior=a,bestnew=b,eligible=int(a>L),possible=int(b<=L<a and win(b,a)),
                    confirmed=int(novel and e<=L<a and win(e,a,row['clear8'],row['instant8'])))
            if role=='R':
                row.update(strict=int(z['src']==1 and win(e,f,row['cold8'],row['noreuse8'],row['stage218'],
                          row['clear8'],row['instant8'])),active=win(e,row['random8'],row['coverage8']))
            rows.append(row)
    return rows


TESTS=[('C','stage21'),('C','nopair'),('R','stage21'),('R','noreuse'),('R','random'),('R','coverage'),('N','noreuse')]
def summarize(rows,out,codes):
    by={(r['stream'],r['rep'],r['role']):r for r in rows if r['panel'] in codes}
    assert len(by)==len(codes)*8*3*3
    events=[]
    for c in codes:
        for g in range(8):
            for s in range(3):
                sid=c+str(g)
                a,b,n=[by[sid,s,r] for r in 'CRN']
                events.append(dict(stream=sid,rep=s,panel=c,shape=a['shape'],eligible=a['eligible'],
                    possible=a['possible'],confirmed=a['confirmed'],available=a['created'],from_c=b['from_c'],
                    strict=b['strict'],joint=a['confirmed']*b['strict'],active=b['active'],
                    joint_active=a['confirmed']*b['strict']*b['active'],wrong=b['reuse']-b['from_c'],off=n['reuse']))
    save(out/('streams_'+codes+'.csv'),events)
    table=[]
    for label in [codes,*codes]:
        for rep in (0,1,2,'all'):
            d={c+str(g):[r for r in events if r['stream']==c+str(g) and rep in (r['rep'],'all')] for c in label for g in range(8)}
            v=dict(panel=label,rep=rep,n=len(d))
            v.update({k:sum(all(r[k] for r in a) for a in d.values()) for k in list(events[0])[4:]})
            v['joint_same_shape']=sum(all(r['joint'] for r in a) and len({r['shape'] for r in a})==1 for a in d.values())
            v['ids']=','.join(sid for sid,a in d.items() if all(r['joint'] for r in a))
            table.append(v)
    save(out/('counts_'+codes+'.csv'),table)
    tests=[]
    picks=np.random.default_rng(211603).integers(0,8,(30000,len(codes),8))+np.arange(len(codes))[None,:,None]*8
    for role,k in TESTS:
        seq=lambda arm:np.array([mean(by[c+str(g),s,role][arm+'8'] for s in range(3)) for c in codes for g in range(8)])
        a,b=seq('main'),seq(k)
        delta=a-b
        lo,hi=np.quantile(delta[picks].mean((1,2)),[.025/7,1-.025/7])
        tests.append(dict(role=role,control=k,chosen=a.mean(),reference=b.mean(),gain=100*(1-a.mean()/b.mean()),
              difference=delta.mean(),lo=lo,hi=hi,wins=sum(delta< -1e-9),ties=sum(abs(delta)<=1.e-9),
              losses=sum(delta>1.e-9),passed=int(hi<(.025 if role=='N' else 0.))))
    save(out/('contrasts_'+codes+'.csv'),tests)
def finish(root,out,n):
    stamp=check();ensure(root)
    with ProcessPoolExecutor(n) as pool:rows=[r for group in pool.map(score_one,cohort(root)) for r in group]
    assert len(rows)==432 and stamp==check()
    ensure(root)
    out.mkdir(parents=True,exist_ok=False)
    save(out/'scores.csv',rows)
    for codes in ('ijkl','mn'):summarize(rows,out,codes)
    (out/'inputs.json').write_text(dump(dict(learner=check('second'),protocol=stamp,predictions=sha(root/'forecasts.lock'))),encoding='utf8')
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    if len(sys.argv)<5:fit_all(root,int(sys.argv[3]))
    finish(root,Path(sys.argv[2]).resolve(),10)
