"""Score only sealed cohorts, including unsuccessful decisions."""
from run21 import *
def evaluate(job):
    root,c,g,rep=job;sid=c+str(g)
    path=root/(sid+'_'+str(rep))
    logs=[json.loads(line0) for line0 in (path/'log.jsonl').read_text('utf8').splitlines()]
    seen=set()
    rows=[]
    with np.load(path/'pred.npz') as preds,np.load(path/'obs.npz') as obs:
        for k,(role,f) in enumerate(curriculum(c,g)):
            log=logs[k]
            obs0=[obs[str(k)+s] for s in 'ruy']
            assert key(obs0)==log['obs']
            sel=log['selected']
            assert min(log['scores'],key=lambda v:v['score'])==sel
            assert not k or log['before']==logs[k-1]['after']
            created=sel['action']=='create';reuse=sel['action']=='reuse'
            m=log['deployed']
            active=log['acquisition']
            stateful=False
            if created or reuse:
                assert key(m['nodes'])==log['op_hash'] and topology(m['nodes'])==log['shape']
                if m['nodes'][0]['op']=='split':
                    stateful=any(j>=7 for j in log['shape'][0]['terms'])
                else:stateful=any(a['integrate'] or a['hold'] or a['tail'] or a['link']>=0 for a in log['shape'])
                model=Fit(m['nodes'],m['style'],np.array(m['offset']),np.array(m['w']),np.array(m['clip']),m['instant'])
                if reuse:
                    idx=sel['src']
                    assert idx<k and logs[idx]['selected']['action']=='create' and logs[idx]['op_hash']==log['op_hash']
                    assert [idx,log['op_hash']] in logs[k-1]['library']
            else:model=old.Box.load(m)
            fresh=created and key(log['shape']) not in seen
            assert fresh==log['fresh']
            shapes={key(topology(z)) for s,z in log['candidates'].items() if not s.startswith('reuse')}
            assert shapes==set(log['topologies'])
            seen.update(shapes)
            row=dict(stream=sid,panel=c,repeat=rep,visit=k,role=role,n=len(obs0[1]),action=sel['action'],name=sel['name'],src=sel['src'],
                fresh=int(fresh),stateful=int(stateful),operator=log.get('op_hash',''),reuse=int(reuse),create=int(created),
                targeted=int(bool(active) and sorted(active['active'])!=sorted(active['coverage'])))
            for h in [32,8]:
                t=probes(c,g,rep,k,h);truth=f(t)
                prefix=str(k)+'_'
                for label in preds.files:
                    if label.startswith(prefix) and label.endswith(str(h)):
                        q=label[len(prefix):]
                        row[q]=mae(preds[label],truth)
                np.testing.assert_allclose(preds[prefix+'chosen'+str(h)],model.rollout(t)[:,-1],rtol=1e-11,atol=1e-10)
            e=row['chosen8']
            row.setdefault('instant8',e)
            row['reuse_c']=int(reuse and sel['src']==1)
            row['transfer']=row['reuse_c']*win(e,row['noreuse8'],row['cold8'],row['clear8'])
            if role=='C':
                prev=np.abs(preds[prefix+'oldmenu']-truth).mean((1,2))
                extra=np.abs(preds[prefix+'newmenu']-truth).mean((1,2))
                assert len(prev)==log['legacy_count']
                assert abs(extra[0]-row['stage198'])<1e-12
                extra_prev=[v for v,s in zip(extra,log['option_kinds']) if s=='reuse']
                ix=[i for i,s in enumerate(log['option_kinds']) if s=='create']
                best=min(ix,key=extra.__getitem__)
                baseline=min([*prev,*extra_prev]);threshold=line(truth)
                opportunity=int(baseline>threshold)
                eligible=opportunity and (e<=threshold) and win(e,baseline)
                discover=int(eligible and fresh and stateful)
                confirmed=discover*win(e,row['clear8'],row['instant8'],row['sysid8'])
                row.update(legacy_n=len(prev),reused_n=len(extra_prev),best19=min(prev),prior=baseline,
                    threshold=threshold,eligible=opportunity,possible=int(opportunity and extra[best]<=threshold and win(extra[best],baseline)),
                    best_new=extra[best],best_new_name=log['option_names'][best],numeric=int(eligible and created),
                    discovery=discover,confirmed=confirmed,active_win=row['targeted']*win(e,row['random8'],row['coverage8']))
            rows.append(row)
    return rows

TESTS=[('C',8,k) for k in ['stage19','sysid','nocreate','random','coverage']]+[('C',32,'stage19'),('R',8,'noreuse'),('N',8,'noreuse')]
def aggregate(rows,out):
    grouped={(r['stream'],r['repeat'],r['role']):r for r in rows}
    assert len(rows)==len(grouped)==320
    streams=[];summary=[]
    for c in 'efgh':
        for g in range(8):
            sid=c+str(g)
            for rep in (0,1):
                a,t,n=[grouped[sid,rep,z] for z in 'CRN']
                u={k:a[k] for k in ['stream','panel','repeat','name','eligible','possible','numeric','discovery','confirmed','targeted','active_win']}
                u.update(reuse_c=t['reuse_c'],strict_reuse=t['transfer'],wrong_source=int(t['reuse'] and not t['reuse_c']),
                         off_target=n['reuse'],from_c_on_n=n['reuse_c'],joint=a['confirmed']*t['transfer'])
                streams.append(u)
    save(out/'streams.csv',streams)
    for c in ['efgh',*'efgh']:
        for repeat in ('first','second','both'):
            s=[r for r in streams if r['panel'] in c]
            rows0=[r for r in s if r['repeat']==0]
            rows1=[r for r in s if r['repeat']==1]
            summary.append(dict(panel=c,scope=repeat,n=len(rows0),**{k:sum(
                a[k] if repeat=='first' else b[k] if repeat=='second' else a[k]*b[k]
                for a,b in zip(rows0,rows1,strict=True)) for k in list(s[0])[4:]}))
    save(out/'counts.csv',summary)
    draws=np.random.default_rng(219103).integers(0,8,(30000,4,8))+np.arange(4)[None,:,None]*8
    contrasts=[]
    for role,h,arm in TESTS:
        def group(label):
            return np.array([mean(grouped[c+str(g),rep,role][label+str(h)] for rep in [0,1]) for c in 'efgh' for g in range(8)])
        a=group('chosen');b=group(arm)
        d=a-b
        lo,hi=np.quantile(d[draws].mean((1,2)),[.025/8,1-.025/8])
        contrasts.append(dict(role=role,h=h,ref=arm,model=a.mean(),base=b.mean(),delta=d.mean(),lo=lo,hi=hi,
            decrease_pct=100*(1-a.mean()/b.mean()),wins=sum(d< -1e-9),ties=sum(abs(d)<=1e-9),losses=sum(d>1e-9),
            passed=int(hi<(.025 if role=='N' else 0))))
    save(out/'contrasts.csv',contrasts)
    print((out/'counts.csv').read_text('utf8'));print((out/'contrasts.csv').read_text('utf8'))
def grade(root,out):
    stamp=verify()
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root)
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(8) as pool:rows=[v for z in pool.map(evaluate,jobs(root)) for v in z]
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root)
    assert verify()==stamp
    save(out/'scores.csv',rows)
    aggregate(rows,out)
    (out/'inputs.json').write_text(dump(dict(model=verify('learner'),worlds=stamp,predictions=sha(root/'forecasts.lock'))),encoding='utf8')
if __name__=='__main__':grade(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
