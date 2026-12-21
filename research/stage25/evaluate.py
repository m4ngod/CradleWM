"""Evaluate only committed predictions. Export aggregate results."""
import run as r
from run import np,g,m,probe,P,dumps,N,REPS,F
import json,sys,csv
from concurrent.futures import ProcessPoolExecutor
from contrasts import PANELS
def wins(x,*others):
    y=min(others)
    return x<=min(.9*y,y-.05)
def put(row,prefix,**items):
    row.update({prefix+'_'+k:v for k,v in items.items()})
def trace(job,f,db):
    if 'state_cal' not in db:return {}
    a=db['state_cal'].ravel()
    b=f(r.calibration(job))[1].ravel()
    slope,offset=np.linalg.lstsq(np.column_stack([a,a*0+1]),b,rcond=None)[0]
    z=db['state_hold']*slope+offset
    h=f(r.test(job,'S',8))[1]
    def r2(a,b):return 1-((a-b)**2).mean()/max(np.var(b),1e-15)
    return dict(r2=r2(z,h),within=r2(z-z.mean(0),h-h.mean(0)),peak=max(db['peak_hold'],db['peak_cal']))
def reference(job,f,db):
    u,y=r.paid(f,job,'S')
    spec=json.loads(str(db['rules']))
    p,q=(g.fit(spec[k],u,y) for k in ('prior','s24raw'))
    pools,noise=r.pools(job,'S')
    gates=[]
    for pool,eps in zip(pools,noise):
        x=pool[g.select(p,q,pool,u)['active']]
        gates.append(g.validate(p,q,x,f(x)[0]+eps)['write'])
    assert gates[0]==db['oldwrite']
    return np.mean(gates)
def assess(job):
    row={}
    with np.load(P/'private'/(r.label(job)+'.npz'),allow_pickle=False) as fp:db=dict(fp)
    methods=('active','random','cover','legacy')
    gates={k:db['S_'+k+'_gate'] for k in methods}
    w=bool(gates['active'][0])
    assert not w or db['grew25']
    row.update(grew24=db['grew24'],grew25=db['grew25'],bounded=db['bounded'],write=w,
               write24=db['oldwrite'],write_rate=gates['active'].mean())
    choices={}
    for role,f in r.panel(*job[:2]).items():
        e={}
        for h in (8,32):
            truth=f(r.test(job,role,h))[0][:,-1]
            for k,out in db.items():
                if k.startswith(role+'_err_') and k.endswith(str(h)):
                    e[k[6:]]=abs(out-truth).mean()
            if h==8:target=truth
        if role=='S':
            gate24=reference(job,f,db)
            t=trace(job,f,db)
            row.update(t)
            recover=bool(t and min(t['within'],t['r2'])>=.8 and t['peak']<50)
            line=.2*max(.1,np.sqrt(np.mean((target-target.mean(0))**2)))
            old=min(e['opt'+str(i)+'8'] for i in range(6))
            out=min(abs(db['external']-target).mean((1,2)).min(),abs(db['flow23']-target).mean())
            p,q=e['prior8'],e['proposal8']
            a=q if w else p
            corr=w and wins(a,p)
            discover=w and old>line and a<=line and wins(a,old,e['clear8'],e['refit8'])
            ext=discover and out>line and wins(a,out)
            good=ext and recover
            row.update(raw_recover=recover,recover=w and recover,correct=corr,
                       discover=discover,external=ext,verified=good,old_miss=old>line,
                       external_miss=out>line,raw_help=wins(q,p),inside=q<=line,
                       state_effect=wins(q,e['clear8'],e['refit8']))
            put(row,role,main=a,s24=e['s248'],initial=p,raw=q,dense=e['dense8'],raw24=e['s24raw8'],
                clear=e['clear8'],refit=e['refit8'],external=out,old=old,line=line,
                main32=e['proposal32'] if w else e['prior32'],s24_32=e['s2432'])
        else:
            p,q=e['stdprior8'],e['stdproposal8']
            a=q if w else p
            reused=w and db[role+'_proposal_take']
            loop=reused and corr and wins(a,e['cold8'],p)
            strict=reused and wins(a,e['cold8'],p,e['graph8'],e['clear8'],e['refit8'])
            b=e['advproposal8'] if w else e['advprior8']
            plus=w and db[role+'_proposal_newtake'] and wins(b,e['scratch8'],e['advprior8'],
                            e['graph8'],e['resource8'],e['clear8'],e['refit8'])
            assert np.isclose(e['stds248'],e['stds24raw8'] if db['oldwrite'] else p)
            put(row,role,main=a,s24=e['stds248'],before=p,provided=q,force=e['proposal8'],force24=e['s24raw8'],
                dense=e['dense8'],cold=e['cold8'],expanded=b,scratch=e['scratch8'],graph=e['graph8'],
                bounded=e['resource8'],refit=e['refit8'],clear=e['clear8'],reuse=reused,takes=db[role+'_proposal_take'],
                loop=loop,strict=strict,plus=plus,joint=strict and discover,trace_joint=strict and discover and recover,
                full=strict and good,fullplus=plus and good,harm=a>p+1e-12,help=a<p-1e-12,
                allharm=q>p+1e-12,allhelp=q<p-1e-12,mean24=p+(e['stds24raw8']-p)*gate24,
                s24_32=e['stds2432'],main32=e['stdproposal32'] if w else e['stdprior32'],
                before32=e['stdprior32'],propose24=e['stds24raw8'],
                same_trigger=p+(q-p)*db['grew24']*gates['legacy'].mean())
            for k,gate in gates.items():row[role+'_avg_'+k]=p+(q-p)*gate.mean()
        if role in 'SRX':
            choices[role]={k:db[role+'_'+k+'_score'] for k in methods}
            for key in ('prior','optimistic','predicted'):choices[role][key]=db[role+'_active_'+key]
            choices[role]['classic']=db[role+'_legacy_classic']
    return row,choices

def screen(rows,choices,mode,base,offer,source,tie):
    p=np.array([row[base] for row in rows])[:,None]
    q=np.array([row[offer] for row in rows])[:,None]
    benefit=p-q
    ranks={k:np.stack([z[source][k] for z in choices]) for k in choices[0][source]}
    ranks['oracle']=np.broadcast_to(benefit,tie.shape)
    prior=ranks['prior']>0
    out={}
    for key in [*ranks,'coin','none','all']:
        tag=mode+'_'+key
        if key=='coin':use=tie*0+.5
        elif key in ('none','all'):use=tie*0+int(key=='all')
        else:
            ids=np.lexsort((tie,ranks[key]),axis=0)[-6:]
            use=np.zeros_like(tie)
            np.put_along_axis(use,ids,1,axis=0)
            assert np.all(use.sum(0)==6)
        out[tag]=(p-use*benefit).mean()
        out[tag+'_gain']=(use*benefit).mean()
        out[tag+'_harm']=(use*(benefit< -1.e-12)).mean()
        out[tag+'_help']=(use*(benefit>1.e-12)).mean()
        if mode=='S':
            take=np.array([s['R_takes'] for s in rows])[:,None]
            out[tag+'_taken']=(use*take).mean()
        if key=='coin':continue
        go=use if key in ('none','all') else (ranks[key]>0).astype(float)
        out[tag+'_free']=(p-go*benefit).mean()
        out[tag+'_fraction']=go.mean()
        change=go-prior.astype(float)
        out[tag+'_flip']=(change!=0).mean()
        out[tag+'_correct']=(change*benefit>1.e-12).mean()
        out[tag+'_hurt']=(change*benefit< -1.e-12).mean()
        out[tag+'_save']=((change>0)&(benefit>1.e-12)).mean()
        out[tag+'_prevent']=((change<0)&(benefit< -1.e-12)).mean()
    return out
def setting(group,k):
    rows,choices=zip(*group)
    record={key:float(np.mean([v[key] for v in rows if key in v])) for key in set().union(*(v.keys() for v in rows))}
    for key in ('recover','verified','R_loop','R_strict','R_plus','R_full','R_fullplus','D_full','X_full'):
        if key in record:record[key+'_repeat']=int(record[key]==1.)
    tie=np.random.default_rng([250312,k]).random((N,REPS))
    for mode,base,offer,src in [('S','R_before','R_provided','S'),('SF','R_before','R_force','S'),
                              ('T','R_before','R_force','R'),('X','X_before','X_force','X')]:
        if base in record:
            data=screen(rows,choices,mode,base,offer,src,tie)
            assert not record.keys() & data.keys(),record.keys() & data.keys()
            record.update(data)
    return record
def analysis(groups):
    stats=[setting(groups[k*N:(k+1)*N],k) for k in range(len(groups)//N)]
    keys=sorted(set.union(*(set(row) for row in stats)))
    cols={key:np.array([s.get(key,np.nan) for s in stats]).reshape(len(F),8) for key in keys}
    def select(letters):return [F.index(c) for c in letters]
    results={}
    for letters in [*F,'ab','abc','de','def','abde','abdef','abcdef']:
        idx=select(letters)
        res={k:values[idx].mean() for k,values in cols.items() if np.isfinite(values[idx]).all()}
        for k in ('r2','within','peak'):
            vs=[s[k] for i,(s,_) in enumerate(groups) if F[i//(8*N)] in letters and k in s]
            if vs:res[k]=np.mean(vs)
        for mode in ('S','SF','T','X'):
            pre=mode+'_'
            if pre+'coin' not in res:continue
            for control in ('active','random','cover','legacy','prior','predicted','classic','optimistic','oracle','coin'):
                a=pre+control
                res[a+'_per_offer']=2*res[a+'_gain']
                res[a+'_harm_share']=2*res[a+'_harm']
                res[a+'_help_share']=2*res[a+'_help']
                possible=res[pre+'coin']-res[pre+'oracle']
                res[a+'_captured']=(res[pre+'coin']-res[a])/possible if possible>1e-12 else 0.
        results[letters]=res
    draws=np.random.default_rng(250329).integers(0,8,(30000,len(F),8))
    comparisons=[]
    for category,tests in PANELS.items():
        for letters,control,treat in tests:
            idx=select(letters)
            d=cols[control]-cols[treat]
            obs=d[idx]
            assert np.isfinite(obs).all()
            boot=d[np.array(idx)[None,:,None],draws[:,idx,:]].mean((1,2))
            adj=.025/len(tests)
            lower,lo,hi,upper=np.quantile(boot,[adj,.025,.975,1-adj])
            comparisons.append(dict(group=category,families=letters,baseline=control,method=treat,
                control_mae=results[letters][control],method_mae=results[letters][treat],delta=obs.mean(),
                lower=lower,upper=upper,lo95=lo,hi95=hi,positive_settings=int((obs>0).sum()),settings=obs.size))
    return results,comparisons

def score(workers):
    r.verify()
    path=P/'private'
    manifest=json.loads((path/'forecast.lock').read_text('utf8'))
    assert set(manifest)=={r.label(j)+'.npz' for j in r.jobs()}
    for name,h in manifest.items():assert r.sha(path/name)==h
    with ProcessPoolExecutor(max_workers=workers) as pool:groups=list(pool.map(assess,r.jobs()))
    results,contrasts=analysis(groups)
    (P/'summary.json').write_text(json.dumps(results,indent=2,sort_keys=True,allow_nan=False,default=lambda v:v.tolist()),'utf8')
    with (P/'contrasts.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(contrasts[0]))
        w.writeheader();w.writerows(contrasts)
    print('Scored',len(groups),'fits',len(contrasts),'contrasts')
if __name__=='__main__':score(int(sys.argv[1]))
