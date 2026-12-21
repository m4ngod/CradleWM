"""Stage 24 locked-forecast scoring. Run after the manifest is complete."""
from run24 import *
import csv

def write(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def line(y):return .2*max(.1,float(np.sqrt(np.mean((y-y.mean(axis=0))**2))))
def wins(a,*others):
    b=min(others)
    return a<=min(b*.9,b-.05)
def trace(f,seed,db):
    x=calibrate(seed)
    z=db['state_cal'].reshape(-1)
    y=f(x)[1].reshape(-1)
    w=np.linalg.lstsq(np.column_stack([z,z*0+1]),y,rcond=None)[0]
    pred=w[0]*db['state_held']+w[1]
    target=f(test(seed,0,8))[1]
    def score(p,t):
        return float(1-np.mean((t-p)**2)/max(1.e-15,np.var(t)))
    return dict(r2=score(pred,target),within=score(pred-pred.mean(0),target-target.mean(0)),
                intercept=float(w[1]),slope=float(w[0]),peak=max(float(db['max_cal']),float(db['max_held'])))
def audit(path):
    check()
    manifest=json.loads((path/'forecast.lock').read_text('utf8'))
    assert len(manifest)==72
    for n,v in manifest.items():
        assert sha(path/n)==v
        assert sha((path/n).with_suffix('.npz'))==json.loads((path/n).read_text('utf8'))['forecast_hash']
    print('Forecast manifest verified',sha(path/'forecast.lock'))
def assess(job):
    folder,c,j,l=job
    sid=c+str(j);name=sid+'_'+str(l)
    d=json.loads((folder/(name+'.json')).read_text('utf8'))
    seed=[ord(c),j,l]
    assert seed==d['seed']
    records=d['records']
    log=d['S']
    spec=log['challenger']
    gate=log['policy']['active']['write']
    assert (spec is not None)==(log['fail']>=2)
    for n,v in log['policy'].items():
        assert v['write']==(v['gain']>.02 and v['z']>1.645)
        assert v['record']==g.digest(records[n])
        assert records[n]==(spec if v['write'] else log['prior_spec'])
    rows=[]
    with np.load(folder/(name+'.npz')) as db:
        for k,(role,f) in enumerate(zip(ROLES,panel(c,j))):
            u,y=paid(f,seed,k)
            if k==0:
                pool=rng(seed,2).uniform(-1,1,(64,2,8,2));pool[:,1,-3:]=pool[:,0,-3:]
                a=g.fit(log['prior_spec'],u,y)
                b=g.fit(spec,u,y) if spec else a
                for kind,i in g.select(a,b,pool,u).items():
                    assert log['policy'][kind]['index']==i
                    obs=f(pool[i])[0]+rng(seed,3).normal(0,.06,(2,8,5))
                    evidence=g.validate(a,b,pool[i],obs)
                    for key,t in evidence.items():
                        assert np.isclose(t,log['policy'][kind][key])
                    if kind=='active':
                        ua,ya=np.concatenate([u,pool[i]]),np.concatenate([y,obs])
                u,y=ua,ya
            np.testing.assert_array_equal(u,db['inputs'+str(k)])
            np.testing.assert_array_equal(y,db['readings'+str(k)])
            s=dict(family=c,setting=sid,acq=l,role=role,trigger=int(spec is not None),
                   write=int(gate),memory=g.digest(records['active']),
                   cwm_time=d[role]['compute'],bench_time=d[role]['base_time'])
            for alg in ['jepa','comet','sysid']:
                s[alg+'_mode']=d[role]['base_methods'][alg][0]
            if k:
                rec=d[role]
                for policy,ch in rec['choices'].items():
                    assert ch['taken']==(ch['cv']<rec['cold_cv'])
                    op=records[policy] if ch['taken'] else rec['cold']
                    assert ch['used']==g.digest(op)
                    if policy=='active':s['reuse']=int(gate and ch['taken'])
            for h in (32,8):
                x=test(seed,k,h)
                truth=f(x)[0][:,-1]
                for label in db.files:
                    if label.startswith(str(k)+'_') and label.endswith('_'+str(h)):
                        n=label.split('_')[1]
                        s[n+str(h)]=float(abs(db[label]-truth).mean())
                if k:
                    op=records['active'] if rec['choices']['active']['taken'] else rec['cold']
                else:op=records['active']
                np.testing.assert_allclose(g.fit(op,u,y).rollout(x)[:,-1],db[f'{k}_active_{h}'],atol=1.e-10)
            s['L']=line(truth)
            a=s['active8']
            s['beats3']=int(wins(a,s['sysid8'],s['comet8'],s['jepa8']))
            if not k:
                s.update(fail=log['fail'],z=log['policy']['active']['z'],probe_gain=log['policy']['active']['gain'],
                     random_write=int(log['policy']['random']['write']),cover_write=int(log['policy']['cover']['write']),
                     old_min=min(s['opt'+str(j)+'8'] for j in range(6)),
                     stage23=float(abs(db['previous']-truth).mean()),
                     stock=float(abs(db['manual']-truth).mean()),
                     old23_min=float(abs(db['external']-truth).mean(axis=(1,2)).min()))
                s['ex_min']=min(s['old23_min'],s['stock'])
                s['bound']=int(s['old_min']>s['L'])
                s['allfailed']=int(s['bound'] and s['ex_min']>s['L'])
                s['threshold_ok']=int(a<=s['L'])
                s['correct']=int(gate and wins(a,s['before8']))
                s['harm']=int(gate and wins(s['before8'],a))
                s['state_ok']=int(gate and wins(a,s['clear8'],s['refit8']))
                s['discover']=int(s['bound'] and s['threshold_ok'] and s['state_ok'] and wins(a,s['old_min']))
                s['external']=int(s['discover'] and s['allfailed'] and wins(a,s['ex_min']))
                if gate:s.update(trace(f,seed,db))
                s['recover']=int(gate and min(s['r2'],s['within'])>=.8 and s['peak']<50)
                s['verified']=int(s['external'] and s['recover'])
                s['all_controls']=int(s['verified'] and s['beats3'] and min(s['jepa8'],s['comet8'],s['sysid8'])>s['L'])
                s['proposal_would_help']=int(spec is not None and wins(s['blind8'],s['before8']))
            else:
                first=rows[0]
                s['loop']=int(s['reuse'] and first['correct'] and wins(a,s['cold8'],s['before8']))
                s['strict']=int(s['reuse'] and wins(a,s['cold8'],s['before8'],s['forced8'],s['clear8'],s['refit8']))
                s['joint']=int(s['strict'] and first['discover'])
                s['joint_trace']=int(s['joint'] and first['recover'])
                s['full']=int(s['strict'] and first['verified'])
                s['full_plus']=int(s['full'] and first['all_controls'])
                s['harm']=int(s['reuse'] and wins(s['before8'],a))
            rows.append(s)
    return rows

def avg(s,n):
    a=[float(r[n]) for r in s if n in r and r[n]!='']
    return float(np.mean(a)) if a else ''
def summarize(rows):
    out=[]
    for fc in ['a','b','c','ab','abc']:
        for role in ROLES:
            grp=[s for s in rows if s['role']==role and s['family'] in fc]
            q=dict(families=fc,role=role,n=len(grp))
            for h in ('8','32'):
                for n in ('active','before','blind','cold','random','cover','clear','refit','forced','jepa','comet','sysid'):
                    if n+h in grp[0]:q[n+h]=avg(grp,n+h)
            for n in 'L old_min ex_min stage23 stock old23_min r2 within'.split():
                if role=='S':q[n]=avg(grp,n)
            for n in 'trigger write random_write cover_write bound allfailed threshold_ok correct harm state_ok discover external recover verified all_controls reuse loop strict joint joint_trace full full_plus beats3 proposal_would_help'.split():
                if n in grp[0]:
                    q[n]=sum(int(r[n]) for r in grp)
                    ids=set(s['setting'] for s in grp)
                    q['repeated_'+n]=sum(all(int(r[n]) for r in grp if r['setting']==i) for i in ids)
            out.append(q)
    return out
def tests(rows):
    idx={(r['setting'],int(r['acq']),r['role']):r for r in rows}
    assert len(idx)==288
    draw=np.random.default_rng(240900).integers(0,8,(30000,3,8))
    draw+=np.arange(3)[None,:,None]*8
    out=[]
    for roles,other in [('R',s) for s in ['before','cold','random','cover']]+[('D','before')]+[('SRD',s) for s in ['jepa','comet','sysid']]:
        def v(alg):
            return np.array([np.mean([float(idx[c+str(j),l,role][alg+'8']) for l in range(3) for role in roles])
                        for c in FAMS for j in range(8)])
        a,b=v('active'),v(other)
        d=a-b
        lo,hi=np.quantile(d[draw].mean(axis=(1,2)),[.025/8,1-.025/8])
        families=d.reshape(3,8).mean(1)
        out.append(dict(roles=roles,vs=other,active=a.mean(),ref=b.mean(),delta=d.mean(),
                    low=lo,high=hi,improvement=1-a.mean()/b.mean(),passed=int(hi<0 and (roles!='SRD' or max(families)<=0)),
                    a=families[0],b=families[1],c=families[2],wins=int((d<-1e-12).sum()),losses=int((d>1e-12).sum())))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    root=P/sys.argv[1]
    audit(root)
    dest=P/sys.argv[2]
    dest.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(6) as workers:
        rows=[s for block in workers.map(assess,jobs(root)) for s in block]
    write(dest/'scores.csv',rows)
    summary=summarize(rows)
    write(dest/'summary.csv',summary)
    tests0=tests(rows)
    write(dest/'primary.csv',tests0)
    for q in tests0:
        print(q['roles'],q['vs'],*(round(q[k],5) for k in ['active','ref','delta','low','high','passed']))
    for q in summary:
        print(q['families'],q['role'],' '.join(k+'='+str(q[k]) for k in 'trigger write correct harm discover recover external verified reuse loop strict joint full'.split() if k in q))
