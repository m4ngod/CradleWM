"""Post-seal evaluation. No training calls or parameter selection on these test outcomes."""
from run import *
POLICIES=['active','random','cover']
def evidence(record):
    z=decision(np.array(record['a']),np.array(record['b']),np.array(record['obs']))
    assert abs(z-record['z'])<1.e-9
    return z
def assess(job):
    root,c,g,s=job
    sid=c+str(g);path=root/(sid+'_'+str(s))
    logs=info(path);donors=gallery(root,c,g,s)
    crosslog=json.loads((path/'gallery.json').read_text('utf8'))
    seen=set();mem=[];rows=[]
    with np.load(path/'pred.npz') as db,np.load(path/'paid.npz') as paid0,np.load(path/'cross.npz') as foreign:
        for k,(role,f) in enumerate(sequence(c,g)):
            z=logs[k];tag=str(k)+'_'
            r,u,y=[paid0[tag+a] for a in 'ruy']
            assert z['index']==k and key([r,u,y])==z['paid']
            assert len(u)==(12 if k<3 else 3)
            who=min(z['order'],key=z['values'].get)
            assert z['winner']==who and min(z['base_order'],key=z['base_scores'].get)==z['baseline']
            assert z['no']==min((a for a in z['order'] if not a.startswith('use')),key=z['values'].get)
            assert z['existing']=={'use'+str(j):logs[j]['op'] for j,_ in mem}
            made=who in z['choices']
            if made:assert z['choices'][who]==z['op']
            assert z['fresh']==(made and fingerprint(z['op']) not in seen)
            if z['op']:assert fingerprint(z['op'])==z['shape']
            seen.update(fingerprint(o) for o in z['choices'].values())
            if made:mem=(mem+[[k,key(z['op'])]])[-4:]
            if z['src']>=0:
                assert [z['src'],key(z['op'])] in mem and z['src']<k
                assert z['op']==logs[z['src']]['op'] and z['same']==logs[z['src']]['winner']
            assert z['memory']==mem
            if k in (0,2):continue
            arr={a[2:]:db[a] for a in db.files if a.startswith(tag)}
            row=dict(stream=sid,panel=c,rep=s,role=role,index=k,who=who,stage22=z['baseline'],src=z['src'],
                     shape=z['shape'],fresh=int(z['fresh']),created=int(made),borrow=int(z['src']>=0),from_c=int(z['src']==1))
            for h in [32,8]:
                x=test(c,g,s,k,h)
                truth=f(x)
                assert truth.shape==(512,5) and np.isfinite(truth).all()
                for a,p in arr.items():
                    if a.endswith(str(h)):row[a]=mae(p,truth)
                if z['op']:
                    np.testing.assert_allclose(build(z['op'],r,u,y).rollout(x)[:,-1],arr['main'+str(h)],rtol=1e-10,atol=1e-9)
            scores=lambda table:abs(table-truth).mean((1,2))
            menu=dict(zip(z['order'],scores(arr['menu']),strict=True))
            e=row['main8'];assert abs(e-menu[who])<1.e-10
            assert abs(row['blocked8']-menu[z['no']])<1.e-10
            if z['src']>=0:assert abs(row['same8']-menu[z['same']])<1e-10
            fixed=min(scores(arr['fixed_set']));line0=line(truth)
            row.update(threshold=line0,best_fixed=fixed)
            if role=='C':
                a=min(scores(arr['prior']));b=min(a,min(scores(arr['expanded'])))
                assert a<=fixed+1.e-10 and b<=row['stage228']+1.e-10
                best=min(menu[k] for k in z['choices'])
                novelty=min(menu[k] for k in z['choices'] if k.startswith('seq_'))
                def pass1(val,base):return int(val<=line0<base and win(val,base))
                def check(base):return int(z['fresh'] and pass1(e,base) and win(e,row['clear8'],row['instant8']))
                row.update(prior=a,expanded=b,best_new=best,best23=novelty,
                    eligible=int(a>line0),possible=pass1(best,a),confirmed=check(a),
                    exclusive_possible=pass1(novelty,b),exclusive=check(b)*int(who.startswith('seq_')))
                pair=logs[2]['pair']
                for mode in POLICIES:
                    za=evidence(pair['c_'+mode]);zb=evidence(pair['d_'+mode])
                    err=lambda v:1. if v>0 else (.5 if v==0 else 0.)
                    row.update({mode+'_zC':za,mode+'_zD':zb,mode+'_error':.5*(err(za)+err(-zb)),
                     mode+'_correct':.5*(int(za< -1.645)+int(zb>1.645)),
                     mode+'_wrong':.5*(int(za>1.645)+int(zb< -1.645))})
            else:
                d=row['challenger8'];assert abs(d-menu[z['challenger']])<1e-10
                row.update(challenger=z['challenger'],can_correct=win(d,e),can_harm=win(e,d),oracle=min(d,e))
                for pol in POLICIES:
                    zz=evidence(z['probe']['t_'+pol]);switch=int(zz>1.645)
                    row.update({pol+'_z':zz,pol+'_switch':switch,pol+'_correct':switch*win(d,e),
                        pol+'_wrong':switch*win(e,d),pol+'_final':d if switch else e})
                call=crosslog[k-3]
                assert call['k']==k and set(call['scores'])=={'local',*donors}
                chosen=min(call['order'],key=call['scores'].get)
                assert chosen==call['winner'] and call['scores']['local']==z['cold_cost']
                row.update(foreign_source=chosen,foreign_n=len(donors),foreign=row['cold8'],foreign_strict=0)
                if chosen!='local':
                    assert chosen!=c and call['digest']==key(donors[chosen]['op'])
                    assert call['method']==donors[chosen]['name']
                    q,a,b=[mae(foreign[tag+n],truth) for n in ('foreign','clear','instant')]
                    local_same=menu[call['method']]
                    row.update(foreign=q,foreign_strict=win(q,local_same,row['cold8'],fixed,a,b),
                        foreign_local=local_same,foreign_clear=a,foreign_instant=b)
                if role=='R':
                    strict=row['from_c']*win(e,row['blocked8'],row['cold8'],fixed,row['stage218'],row['clear8'],row['instant8'])
                    row.update(original=strict,strict=strict*win(e,row['same8']))
            rows.append(row)
    return rows

TESTS=[('C','main8','stage228'),('R','main8','stage228'),('R','main8','blocked8'),('N','main8','blocked8'),
       ('R','foreign','cold8'),('RN','active_final','random_final'),('RN','active_final','cover_final'),
       ('RN','active_final','main8'),('C','active_error','random_error'),('C','active_error','cover_error')]
def tables(rows,out):
    idx={(r['stream'],r['rep'],r['role']):r for r in rows}
    assert len(rows)==len(idx)==288
    names=[c+str(g) for c in CODES for g in range(8)]
    events=[]
    for sid in names:
        for s in range(3):
            a,b,n=[idx[sid,s,r] for r in 'CRN']
            v=dict(stream=sid,panel=sid[0],rep=s,shape=a['shape'])
            v.update({k:a[k] for k in ['eligible','possible','confirmed','exclusive_possible','exclusive']})
            v.update({k:b[k] for k in ['from_c','original','strict','foreign_strict']})
            v.update(registered=a['created'],joint=a['confirmed']*b['strict'],old_joint=a['confirmed']*b['original'],
                exclusive_joint=a['exclusive']*b['strict'],wrong=b['borrow']-b['from_c'],
                n_use=n['borrow'],foreign_use=int(b['foreign_source']!='local'))
            events.append(v)
    save(out/'streams.csv',events)
    counts=[]
    for label in [CODES,*CODES]:
        for s in [0,1,2,'all']:
            d={sid:[e for e in events if e['stream']==sid and s in ('all',e['rep'])] for sid in names if sid[0] in label}
            q=dict(panel=label,rep=s,n=len(d))
            for k in list(events[0])[4:]:q[k]=sum(all(r[k] for r in a) for a in d.values())
            q['same_shape']=sum(all(r['joint'] for r in a) and len({r['shape'] for r in a})==1 for a in d.values())
            q['ids']=','.join(sid for sid,a in d.items() if all(r['joint'] for r in a))
            counts.append(q)
    save(out/'counts.csv',counts)
    stats=[]
    rng=np.random.default_rng(230103)
    draw=rng.integers(0,8,(30000,4,8))+np.arange(4)[None,:,None]*8
    shared=rng.integers(0,8,(30000,1,8))+np.arange(4)[None,:,None]*8
    for j,(roles,left,right) in enumerate(TESTS,1):
        vec=lambda k:np.array([mean(idx[sid,s,t][k] for s in range(3) for t in roles) for sid in names])
        x,y=vec(left),vec(right);diff=x-y
        conf=lambda samples:np.quantile(diff[samples].mean((1,2)),[.0025,.9975])
        lo,hi=conf(draw);a,b=conf(shared)
        stats.append(dict(test=j,roles=roles,left=left,control=right,mean=x.mean(),ref=y.mean(),delta=diff.mean(),
              lo=lo,hi=hi,block_lo=a,block_hi=b,wins=int(sum(diff< -1.e-9)),ties=int(sum(abs(diff)<=1.e-9)),
              losses=int(sum(diff>1.e-9)),passed=int(hi<(.025 if j==4 else 0.))))
    save(out/'tests.csv',stats)
    actions=[]
    for label in [CODES,*CODES]:
        for mode in POLICIES:
            z=[r for r in rows if r['panel'] in label and r['role']=='C']
            w=[r for r in rows if r['panel'] in label and r['role'] in 'RN']
            q=dict(panel=label,method=mode,duels=len(z)*2,open_n=len(w))
            for a in ('error','correct','wrong'):q['dual_'+a]=mean(r[mode+'_'+a] for r in z)
            for a in ('switch','correct','wrong'):q[a]=sum(r[mode+'_'+a] for r in w)
            for a in ('can_correct','can_harm'):q[a]=sum(r[a] for r in w)
            for a in ('oracle','main8',mode+'_final'):q['final' if a.endswith('final') else a]=mean(r[a] for r in w)
            actions.append(q)
    save(out/'probes.csv',actions)
def grade(root,out,n):
    lock('study')
    before=json.loads((root/'forecasts.lock').read_text('utf8'));assert before==hashes(root)
    with ProcessPoolExecutor(n) as pool:rows=[v for group in pool.map(assess,jobs(root)) for v in group]
    assert before==hashes(root)
    out.mkdir(exist_ok=False,parents=True);save(out/'scores.csv',rows);tables(rows,out)
    (out/'inputs.json').write_text(dump(dict(design=lock(),study=lock('study'),forecasts=sha(root/'forecasts.lock'))),encoding='utf8')
if __name__=='__main__':grade(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),int(sys.argv[3]))
