"""Re-acquire all models and histories. The role mixture never enters a learner."""
import run as r
from run import np,g,m,probe,P,F,N,REPS,dumps,json,sys,ProcessPoolExecutor
from evaluate import wins,screen
import csv
def new(job,role,tag):
    return np.random.default_rng([250491,ord(job[0]),*job[1:],ord(role),tag])
r.rng=new
def check():
    r.verify()
    for key,h in json.loads((P/'replication.lock').read_text('utf8')).items():assert r.sha(P/key)==h
def mixed(job):
    c,j,l=job
    return 'RX'[int(np.random.default_rng([250493,ord(c),j]).permutation(N)[l]>=6)]
def work(job):
    c,j,l=job
    panel=r.panel(c,j)
    f=panel['S']
    u,y=r.paid(f,job,'S')
    p,b,q,menu=m.compete(u,y,r.num(job,'S'))
    db={}
    if c in 'abc':r.experiment(job,'S',f,p,q,u,y,db)
    pools,noise=r.pools(job,'S')
    for tag,rival in [('old',b),('latest',q)]:
        x=pools[0][g.select(p,rival,pools[0],u)['active']]
        z=f(x)[0]+noise[0]
        db[tag]=g.validate(p,rival,x,z)['write']
    full,t=np.concatenate([u,x]),np.concatenate([y,z])
    test=r.test(job,'S',8)
    db['S_prior']=m.fit(p.spec,full,t).rollout(test)[:,-1]
    db['S_proposal']=m.fit(q.spec,full,t).rollout(test)[:,-1]
    spec=dict(prior=r.frozen_spec(p),proposal=r.frozen_spec(q),
              s24=r.frozen_spec(b if db['old'] else p))
    for role in 'RX' if c in 'abc' else 'R':
        f=panel[role]
        entries=r.future(f,job,role,spec,db)
        test=r.test(job,role,8)
        for k in ('stds24','stdprior','stdproposal','proposal','cold','refit','clear','graph',
                  'advprior','advproposal','scratch','resource'):
            db[role+'_'+k]=entries[k].rollout(test)[:,-1]
    path=P/'private'/'fresh'/(r.label(job)+'.npz')
    np.savez(path,**db)
    return path.name,r.sha(path)
def run(workers):
    check()
    root=P/'private'/'fresh'
    root.mkdir(exist_ok=True,parents=True)
    assert not (root/'sealed.lock').exists()
    log={}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i,(name,h) in enumerate(ex.map(work,r.jobs())):
            log[name]=h
            if i%48==47:print(i+1,flush=True)
    check()
    with (root/'sealed.lock').open('x',encoding='utf8') as f:f.write(dumps(log))
def scoreone(job):
    with np.load(P/'private'/'fresh'/(r.label(job)+'.npz'),allow_pickle=False) as fp:d=dict(fp)
    panels=r.panel(*job[:2])
    row={}
    choices={}
    w=bool(d['latest'])
    for role in ('SRX' if job[0] in 'abc' else 'SR'):
        truth=panels[role](r.test(job,role,8))[0][:,-1]
        def e(k):return np.abs(d[role+'_'+k]-truth).mean()
        if role=='S':
            row['S_prior']=e('prior')
            row['S_policy']=e('proposal') if w else e('prior')
            correct=w and wins(e('proposal'),e('prior'))
        else:
            p,q=e('stdprior'),e('stdproposal')
            a=q if w else p
            if role=='R':
                reuse=w and d['R_proposal_take']
                row.update(old=e('stds24'),policy=a,prior=p,offered=q,write=w,
                    loop=reuse and correct and wins(a,p,e('cold')),
                    strict=reuse and wins(a,p,e('cold'),e('refit'),e('clear'),e('graph')),
                    plus=w and d['R_proposal_newtake'] and wins(e('advproposal'),e('advprior'),e('scratch'),
                          e('resource'),e('graph'),e('refit'),e('clear')),R0=p,R1=e('proposal'))
            if job[0] in 'abc' and role==mixed(job):row.update(M0=p,M1=e('proposal'),M_veto=q)
        if role=='S' and job[0] not in 'abc':continue
        a={k:d[role+'_'+k+'_score'] for k in ['active','random','legacy','cover']}
        for k in ('prior','predicted'):a[k]=d[role+'_active_'+k]
        choices[role]=a
        if role!='S' and job[0] in 'abc' and role==mixed(job):choices['mix']=a
    return row,choices
def aggregate(i,items):
    rows,choices=zip(*items)
    out={k:np.mean([v[k] for v in rows]) for k in rows[0]}
    for k in ('strict','loop','plus'):out[k+'_repeat']=out[k]==1.
    tie=np.random.default_rng([250494,i]).random((N,REPS))
    out.update(screen(rows,choices,'T','R0','R1','R',tie))
    if 'M0' in out:
        assert sum(mixed(j)=='R' for j in r.jobs()[i*N:(i+1)*N])==6
        out.update(screen(rows,choices,'M','M0','M1','mix',tie))
        out.update(screen(rows,choices,'U','M0','M1','S',tie))
    return out
def score():
    check()
    root=P/'private'/'fresh'
    log=json.loads((root/'sealed.lock').read_text('utf8'))
    assert len(log)==576
    for k,v in log.items():assert r.sha(root/k)==v
    groups=[scoreone(job) for job in r.jobs()]
    stats=[aggregate(k,groups[k*N:(k+1)*N]) for k in range(48)]
    cols={key:np.array([s.get(key,np.nan) for s in stats]).reshape(6,8) for key in stats[0]}
    draw=np.random.default_rng(250492).integers(0,8,(30000,6,8))
    means={}
    def ids(letters):return [F.index(c) for c in letters]
    for letters in [*F,'abc','ab','def','de','abde',F]:
        means[letters]={k:v[ids(letters)].mean() for k,v in cols.items() if np.isfinite(v[ids(letters)]).all()}
    tests=dict(policy=[(s,'old','policy') for s in ['a','b','ab','def',F]]+[(F,'offered','policy')],
        quota=[(s,k+'_'+ctrl,k+'_active') for k,s in [('T',F),('T','abde'),('M','abc')]
               for ctrl in ('coin','random','cover','legacy','prior','predicted')],
        free=[('abc','M_'+ctrl+'_free','M_active_free') for ctrl in ('none','all','prior','random','cover','legacy')]+[('abc','M_veto','M_active_free')])
    contrasts=[]
    for group,items in tests.items():
        for s,ctrl,treat in items:
            sel=ids(s)
            d=cols[ctrl]-cols[treat]
            boot=d[np.arange(6)[None,:,None],draw][:,sel].mean((1,2))
            a=.025/len(items)
            lo,hi=np.quantile(boot,[a,1-a])
            contrasts.append(dict(group=group,panel=s,control=ctrl,method=treat,delta=d[sel].mean(),lower=lo,upper=hi))
    (P/'replication.json').write_text(json.dumps(dict(means=means,contrasts=contrasts),indent=2,allow_nan=False),'utf8')
if __name__=='__main__':
    if sys.argv[1]=='seal':
        names=['replicate.py','REPLICATION.md','protocol.lock','evaluate.py']
        with (P/'replication.lock').open('x',encoding='utf8') as f:f.write(dumps({n:r.sha(P/n) for n in names}))
    elif sys.argv[1]=='score':score()
    else:run(int(sys.argv[1]))
