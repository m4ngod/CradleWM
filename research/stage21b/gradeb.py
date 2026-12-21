"""Blind grading, after all streams have been sealed."""
from generate import *

def grade(job):
    root,c,g,rep=job
    sid=c+str(g);folder=root/(sid+'_'+str(rep))
    logs=[json.loads(z) for z in (folder/'log.jsonl').read_text('utf8').splitlines()]
    assert len(logs)==5
    rows=[];seen=set();memory=[]
    with np.load(folder/'pred.npz') as pred,np.load(folder/'paid.npz') as obs:
        for k,(role,device) in enumerate(sequence(c,g)):
            log=logs[k];assert log['index']==k
            paid={a[2:]:obs[a] for a in obs.files if a.startswith(str(k)+'_')}
            assert key(paid)==log['paid']
            arr={a[2:]:pred[a] for a in pred.files if a.startswith(str(k)+'_')}
            desc=log['items'];sel=log['selected'];choices=log['choices']
            assert len(paid['u'])==(9 if k<3 else 3)
            byname={d['name']:d for d in desc}
            assert len(desc)==len(byname) and byname[choices['main']]==sel
            for branch,evidence in log['trials'].items():
                ids=evidence['ids'];scores=evidence['scores']
                assert len(ids)==3 and len(set(ids))==3 and all(0<=z<64 for z in ids)
                permit=[q['name'] for q in desc if branch!='independent' or q['kind']!='use']
                assert set(permit)==set(scores)
                assert min(permit,key=scores.get)==choices[branch]
                if branch!='independent':
                    assert min([a for a in permit if byname[a]['kind']!='use'],key=scores.get)==choices['no_'+branch]
            fresh=sel['kind'] in ('create','bank')
            assert log['novel']==(fresh and sel['shape'] not in seen)
            for d in desc:
                if d['op']:
                    assert key(d['op'])==d['digest'] and signature(d['op'])==d['shape']
                    assert temporal(d['op'])==d['stateful']
                if d['kind']=='use':
                    assert [d['src'],d['digest']] in memory and d['src']<k
                    assert logs[d['src']]['selected']['op']==d['op']
                if d['kind'] in ('create','bank'):seen.add(d['shape'])
            if fresh:memory=(memory+[[k,sel['digest']]])[-4:]
            assert log['memory']==memory
            row=dict(stream=sid,panel=c,rep=rep,role=role,k=k,fit=len(paid['u']),name=sel['name'],kind=sel['kind'],
                src=sel['src'],shape=sel['shape'],op=sel['digest'],new=int(log['novel']),temporal=int(sel['stateful']),
                saved=int(sel['kind']=='use'),from_c=int(sel['kind']=='use' and sel['src']==1))
            for h in [32,8]:
                test=probes(c,g,rep,k,h)
                clean=device(test)
                assert clean.shape==(512,5)
                for name,v in arr.items():
                    if name.endswith(str(h)):
                        assert v.shape==clean.shape
                        row[name]=mae(v,clean)
            menu=np.abs(arr['menu']-clean).mean((1,2))
            err={d['name']:float(v) for d,v in zip(desc,menu,strict=True)}
            for tag,name in choices.items():assert abs(err[name]-row[tag+'8'])<1.e-10
            best_fixed=min([err[a] for a in FIX]+[row['full_'+a+'8'] for a in FIX])
            row.update(fixed_fit=err['fixed'],best_fixed=best_fixed,threshold=line(clean))
            e=row['main8']
            if role=='C':
                old_err=np.abs(arr['old']-clean).mean((1,2))
                full_err=np.abs(arr['shadow']-clean).mean((1,2))
                assert len(old_err)==sum(log['legacy_n'])
                assert len(full_err)==len(log['previous_set'])
                def subset(kind):
                    return [float(v) for v,d in zip(full_err,log['previous_set']) if d['action']==kind]
                candidates=[d for d in desc if d['kind'] in ('create','bank')]
                prior=min([best_fixed,*old_err,*subset('reuse'),row['sysfull8'],*[err[d['name']] for d in desc if d['kind'] not in ('create','bank')]])
                expanded=min([prior,*subset('create'),*[err[d['name']] for d in candidates if d['kind']=='create']])
                original=min([*old_err,*subset('reuse'),*[err[d['name']] for d in desc if d['kind']=='use']])
                def possible(items,ref):
                    b=min([err[d['name']] for d in items])
                    return int(b<=row['threshold']<ref and win(b,ref))
                def confirmed(ref):
                    return int(log['novel'] and sel['stateful'] and e<=row['threshold']<ref
                              and win(e,ref,row['clear8'],row['instant8']))
                bank_only=[d for d in candidates if d['kind']=='bank']
                row.update(prior=prior,expanded=expanded,oldbest=original,eligible=int(prior>row['threshold']),
                    bestnew=min(err[d['name']] for d in candidates),bestbank=min(err[d['name']] for d in bank_only),
                    possible=possible(candidates,prior),exclusive_possible=possible(bank_only,expanded),
                    confirmed=confirmed(prior),exclusive=int(sel['kind']=='bank')*confirmed(expanded),
                    numeric=int(fresh and e<=row['threshold']<prior and win(e,prior)),
                    discovers_without_fixed=confirmed(min(original,row['sysfull8'],err['sysid'])))
            if role in ('R','N'):
                sub=log['trials']
                row.update(active_diff_random=int(set(sub['main']['ids'])!=set(sub['random']['ids'])),
                     active_diff_cover=int(set(sub['main']['ids'])!=set(sub['coverage']['ids'])),
                     action_gain=win(e,row['random8'],row['coverage8']),
                     random_c=int(byname[choices['random']]['src']==1),coverage_c=int(byname[choices['coverage']]['src']==1))
            if role=='R':
                strong=win(e,row['no_main8'],row['cold8'],row['clear8'])
                strict=row['from_c']*strong*win(e,best_fixed)
                row.update(strict=strict,old_strict=strong*row['from_c'],end_to_end=strict*win(e,row['independent8']),
                    available=int('force_c8' in row),forced=int('force_c8' in row and win(row['force_c8'],row['force_clear8'],
                    row['no_main8'],row['cold8'],best_fixed)))
            rows.append(row)
    return rows

TESTS=[('C','nocreate'),('C','nobank'),('C','stage21'),('C','full_fixed'),('R','no_main'),('R','independent'),
       ('R','random'),('R','coverage'),('R','stage21'),('N','independent')]
def summary(rows,out,codes=PANELS):
    n=len(codes)*8
    by={(a['stream'],a['rep'],a['role']):a for a in rows}
    assert len(by)==len(rows)==n*REPS*5
    events=[]
    for c in codes:
        for g in range(8):
            for s in range(REPS):
                sid=c+str(g)
                q,r,z=[by[sid,s,role] for role in 'CRN']
                v=dict(stream=sid,panel=c,rep=s,shape=q['shape'])
                v.update({a:q[a] for a in ['eligible','possible','numeric','confirmed','exclusive_possible','exclusive','discovers_without_fixed']})
                v.update({a:r[a] for a in ['available','from_c','old_strict','strict','end_to_end','forced','action_gain','random_c','coverage_c']})
                v.update(joint=q['confirmed']*r['strict'],pure=q['exclusive']*r['strict'],
                         strict_active=q['confirmed']*r['end_to_end']*r['action_gain'],
                         wrong=r['saved']-r['from_c'],unrelated=z['saved'],c_on_n=z['from_c'])
                events.append(v)
    save(out/'streams.csv',events)
    group=[]
    for label in [codes,*codes]:
        s0=[e for e in events if e['panel'] in label]
        for scope,idx in [('1',[0]),('2',[1]),('3',[2]),('first_two',[0,1]),('all',[0,1,2])]:
            d={e['stream']:[p for p in s0 if e['stream']==p['stream'] and p['rep'] in idx] for e in s0}
            v=dict(panel=label,scope=scope,n=len(d))
            for k in list(s0[0])[4:]:v[k]=sum(all(p[k] for p in a) for a in d.values())
            v['same_shape']=sum(all(p['confirmed'] for p in a) and len({p['shape'] for p in a})==1 for a in d.values())
            v['joint_ids']=','.join(sid for sid,a in d.items() if all(p['joint'] for p in a))
            group.append(v)
    save(out/'counts.csv',group)
    table=[]
    picks=np.random.default_rng(211503).integers(0,8,(30000,len(codes),8))+8*np.arange(len(codes))[None,:,None]
    for role,name in TESTS:
        def vec(label):
            return np.array([mean(by[c+str(g),s,role][label+'8'] for s in range(REPS)) for c in codes for g in range(8)])
        a=vec('main');b=vec(name);d=a-b
        lo,hi=np.quantile(d[picks].mean((1,2)),[.025/len(TESTS),1-.025/len(TESTS)])
        table.append(dict(role=role,control=name,chosen=a.mean(),reference=b.mean(),difference=d.mean(),
                lo=lo,hi=hi,gain=100*(1-a.mean()/b.mean()),wins=sum(d< -1.e-9),ties=sum(abs(d)<=1.e-9),
                losses=sum(d>1.e-9),passed=int(hi<(.025 if role=='N' else 0.))))
    save(out/'contrasts.csv',table)
    print((out/'contrasts.csv').read_text('utf8'));print(*group[:5],sep='\n')
def score(root,out,n,func=grade,codes=PANELS):
    freeze()
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root,codes)
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(n) as pool:rows=[v for z in pool.map(func,jobs(root,codes)) for v in z]
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root,codes)
    save(out/'scores.csv',rows);summary(rows,out,codes)
    (out/'inputs.json').write_text(dump(dict(agent=freeze('agent'),protocol=freeze(),forecasts=sha(root/'forecasts.lock'))),encoding='utf8')
if __name__=='__main__':score(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),int(sys.argv[3]))
