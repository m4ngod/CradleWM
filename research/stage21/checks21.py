"""Independent summaries, supplementary fixed-filter diagnostics and consistency checks."""
from run21 import *
from stress21 import Simple
from collections import defaultdict
def validate():
    verify()
    T=P/'results'/'main'
    source=read(T/'scores.csv')
    assert len(source)==320
    assert len({(v['stream'],v['repeat'],v['role']) for v in source})==320
    draws=np.random.default_rng(219103).integers(0,8,(30000,4,8))
    for claim in read(T/'contrasts.csv'):
        tmp=defaultdict(list)
        for r in source:
            if r['role']==claim['role']:
                tmp[r['stream']].append(float(r['chosen'+claim['h']])-float(r[claim['ref']+claim['h']]))
        assert all(len(l)==2 for l in tmp.values()) and len(tmp)==32
        vals=np.array([mean(l) for i,l in sorted(tmp.items())]).reshape(4,8)
        dif=np.stack([vals[k,draws[:,k]] for k in range(4)]).mean((0,2))
        limits=np.percentile(dif,[.3125,99.6875])
        np.testing.assert_allclose([vals.mean(),*limits],[float(claim[k]) for k in ['delta','lo','hi']],rtol=0,atol=1e-12)
    print('Eight stratified contrasts verified.')
    old=read(P/'results/history.csv')
    assert sum(int(r['old_count']) for r in old)==2108
    for r in read(P/'results/privileged.csv'):
        q=next(t for t in old if t['stream']==r['stream'])
        assert win(float(r['privileged8']),float(q['old_best'])) and float(r['privileged8'])<=float(q['test_threshold'])
    print('All privileged fits also meet the stricter full-menu margins.')
    tables=[]
    for suite,data in [('primary',source),('familiar',read(P/'results/familiar.csv'))]:
        item={(r['stream'],r['repeat'],r['role']):r for r in data}
        assert len(item)==320
        total=[]
        for v in data:
            if v['role']!='C':continue
            name,rep=v['stream'],v['repeat']
            u=item[name,rep,'R'];n=item[name,rep,'N']
            e=float(v['chosen8']);b=float(v['prior']);t=float(v['threshold'])
            stringent=lambda err,ref:ref-err>=.05 and err<=.9*ref
            ok=(v['action']=='create' and int(v['stateful']) and int(v['fresh']) and
                b>t>=e and all(stringent(e,float(v[k])) for k in ('clear8','instant8','sysid8','prior')))
            reuse=u['action']=='reuse' and u['src']=='1'
            if reuse:assert u['operator']==v['operator'] and v['action']=='create'
            trans=reuse and all(stringent(float(u['chosen8']),float(u[k])) for k in ('clear8','noreuse8','cold8'))
            assert int(ok)==int(v['confirmed']) and int(trans)==int(u['transfer'])
            total.append(dict(stream=name,rep=rep,possible=int(v['possible']),confirmed=int(ok),
                strict_sysid=int(ok and float(v['sysid8'])>t),use=int(reuse),transfer=int(trans),
                false_use=int(n['reuse']),joint=int(ok and trans),with_action=int(ok and trans and int(v['active_win']))))
        for group in ['all',*sorted(set(k['panel'] for k in data))]:
            d=[v for v in total if group=='all' or v['stream'][0]==group]
            for scope in ['0','1','twice']:
                res={}
                for k in list(d[0])[2:]:
                    a,b=[{x['stream'] for x in d if x['rep']==i and x[k]} for i in ['0','1']]
                    sel=a if scope=='0' else b if scope=='1' else a&b
                    res[k]=len(sel)
                    if k=='joint':res['joint_ids']=','.join(sorted(sel))
                tables.append(dict(suite=suite,group=group,scope=scope,**res))
    save(P/'results/intersections.csv',tables)
    for r in tables:
        if r['group']=='all':print(r)
    for r in source:assert abs(float(r['matched8'])-float(r['chosen8']))<1.e-10
    print('Matched split readouts leave every deployment score identical.')

def fixed(job):
    root,c,g,rep=job
    path=root/(c+str(g)+'_'+str(rep))
    with np.load(path/'obs.npz') as src:
        r,u,y=[src['1'+k] for k in 'ruy']
    # Four static controls, specified after inspecting the primary scores.
    nodes=lambda a,p:unpack(np.array([a,p,0,1.,0.,-1,0.,0.]))
    # Same number of features as the three-state energy deployments.
    angles=np.pi*np.array([0,.5,.25])
    candidates=dict(memoryless=[nodes(a,0) for a in angles],
        fixed=[nodes(a,.72) for a in angles],
        multiscale=[nodes(a,b) for a,b in zip(angles,[.35,.72,.92])],
        wide=[nodes(a,b) for a in angles for b in [.35,.72,.92]])
    models={k:Simple(r,u,y,v) for k,v in candidates.items()}
    probes=np.random.default_rng([219105,ord(c),g,rep,1]).uniform(-1,1,(4096,8,2))
    truth=curriculum(c,g)[1][1](probes)
    return dict(stream=c+str(g),repeat=rep,**{k:mae(m.rollout(probes)[:,-1],truth) for k,m in models.items()})

if __name__=='__main__':
    validate()
    with ProcessPoolExecutor(6) as pool:new=list(pool.map(fixed,jobs(P/'runs')))
    for v in new:
        q=next(t for t in read(P/'results/stress.csv') if t['stream']==v['stream'] and t['role']=='C' and t['repeat']==str(v['repeat']))
        for a in ['chosen','threshold','prior','simple','confirmed']:v[a]=q[a]
        if int(q['confirmed']):print(v)
    save(P/'results/filters.csv',new)
    for c in ['efgh',*'efgh']:
        print(c,[(k,round(mean(float(x[k]) for x in new if x['stream'][0] in c),5)) for k in ('chosen','memoryless','fixed','multiscale','wide')])
