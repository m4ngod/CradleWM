"""Post-hoc analyses only. Never used to select or redefine main outcomes."""
from stress21 import Simple
from run21 import *
from familiar21 import oldseq
def test(job):
    row,cohort,extra=job
    sid=row['stream'];c=sid[0];g=int(sid[1]);rep=int(row['repeat']);k=int(row['visit'])
    role=row['role']
    root=P/cohort/(sid+'_'+str(rep))
    logs=[json.loads(s) for s in (root/'log.jsonl').read_text('utf8').splitlines()]
    log=logs[k]
    real,dev=(curriculum if cohort=='runs' else oldseq)(c,g)[k]
    assert real==role
    with np.load(root/'obs.npz') as z:r,u,y=[z[str(k)+a] for a in 'ruy']
    assert key([r,u,y])==log['obs']
    if role=='C':
        basis=[unpack(np.array([a,.72,0,1.,0.,-1,0.,0.])) for a in np.pi*np.array([0,.5,.25])]
        model=Simple(r,u,y,basis)
    else:
        if 'reuse1' not in log['candidates']:return []
        best=min((a for a in log['scores'] if a['src']==1),key=lambda v:v['score'])
        nodes=log['candidates']['reuse1']
        assert key(nodes)==logs[1]['op_hash']
        model=fit(r,u,y,nodes,best['name'].split('/')[1])
        cleared=deepcopy(model);cleared.nodes=reset_nodes(nodes)
    ans=[]
    for n in ([512,4096] if extra else [512]):
        t=probes(c,g,rep,k,8) if n==512 else np.random.default_rng([219105,ord(c),g,rep,k]).uniform(-1,1,(4096,8,2))
        target=dev(t)
        err=mae(model.rollout(t)[:,-1],target)
        score=lambda name:float(row[name+'8'] if n==512 else extra[name])
        out=dict(cohort=cohort,stream=sid,repeat=rep,role=role,tests=n,selected=score('chosen'),diagnostic=err,L=line(target))
        if role=='C':
            prev=float(row['prior'] if n==512 else extra['prior'])
            assert abs(line(target)-float((row if n==512 else extra)['threshold']))<1e-12
            out.update(against_prior=prev,fixed_numeric=int(prev>line(target)>=err and win(err,prev)),
                  confirmed=int(row['confirmed']),wins_fixed=win(score('chosen'),err))
        else:
            e0=mae(cleared.rollout(t,True)[:,-1],target)
            if n==4096:assert abs(err-float(extra['forced']))<1e-10
            used=int(row['reuse_c'])
            if used:assert abs(err-score('chosen'))<1e-10
            strong=win(err,score('noreuse'),score('cold'),e0)
            if used and n==512:assert strong==int(row['transfer'])
            out.update(forced_name=best['name'],used=used,erase=e0,noreuse=score('noreuse'),cold=score('cold'),
                       beats_fits=win(err,score('noreuse'),score('cold')),beats_all=strong)
        ans.append(out)
    return ans
if __name__=='__main__':
    verify()
    tasks=[]
    sup={(r['stream'],r['repeat'],r['role']):r for r in read(P/'results/stress.csv')}
    for cohort,src in [('runs','main/scores.csv'),('familiar','familiar.csv')]:
        for r in read(P/'results'/src):
            if r['role'] not in ('C','R'):continue
            tasks.append((r,cohort,sup[r['stream'],r['repeat'],r['role']] if cohort=='runs' else None))
    with ProcessPoolExecutor(6) as pool:out=[row for group in pool.map(test,tasks) for row in group]
    save(P/'results/diagnostics.csv',out)
    for co,n in [('runs',512),('runs',4096),('familiar',512)]:
        v=[r for r in out if r['cohort']==co and r['tests']==n]
        for f in sorted({r['stream'][0] for r in v}):
            a=[r for r in v if r['stream'][0]==f and r['role']=='C']
            assert len(a)==16
            print(co,n,f,'selected/fixed',round(mean(r['selected'] for r in a),6),round(mean(r['diagnostic'] for r in a),6),
                'fixed numeric',sum(r['fixed_numeric'] for r in a),'confirmed beating fixed',sum(r['confirmed']*r['wins_fixed'] for r in a))
        b=[r for r in v if r['role']=='R']
        print('Records/2/3/used',len(b),sum(r['beats_fits'] for r in b),sum(r['beats_all'] for r in b),
              sum(r['used']*r['beats_all'] for r in b))
        if co=='runs':print([(r['stream'],r['repeat'],r['used']) for r in b if r['beats_all']])
