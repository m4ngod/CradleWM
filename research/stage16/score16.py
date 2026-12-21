"""Execute only after all predictions are sealed. See PLAN.md for the locked estimands."""
from run16 import *
import csv
from cwm16 import key,restore,tag
from freeze import sha
from language15 import digest
from pathlib import Path
from itertools import chain
import gzip
ALL=(*ARMS,*NEURAL)
PHASE=[1,1,2,3,4,5,6,7,8]

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        c=csv.DictWriter(f,list(rows[0]))
        c.writeheader()
        c.writerows(rows)

def read(path):
    with path.open('r',encoding='utf8') as f:
        return list(csv.DictReader(f))

def jsonl(p):
    return [json.loads(s) for s in p.read_text().splitlines()]

def win(v,b):
    return int(v<=min((1-MARGIN)*b,b-TOL))

def ready(root):
    verify(True)
    assert not (root/'failed').exists()
    locked={}
    for policy in POLICIES:
        for c in "abcd":
            for g in range(N_REPLICATES):
                folder=root/policy/(c+str(g))
                assert (folder/'done').is_file() and (folder/'ready').is_file()
                for p in sorted(folder.iterdir()):
                    locked[p.relative_to(root).as_posix()]=sha(p)
    file=root/'forecasts.lock'
    if file.exists():
        assert json.loads(file.read_text())==locked
    else:
        with file.open('x',newline='\n') as f:
            f.write(json.dumps(locked,sort_keys=True,indent=1)+'\n')
    return sha(file)

def loss(x,y):
    return float(abs(x-y).mean())

def evaluate(job):
    root,policy,c,g=job
    sid=c+str(g)
    folder=root/policy/sid
    seq=sequence(c,g)
    logs=jsonl(folder/'decisions.jsonl')
    snaps=jsonl(folder/'snapshots.jsonl')
    traces=np.load(folder/'traces.npz')
    neural={k:np.load(folder/(k+'.npz')) for k in NEURAL}
    for arm in NEURAL:
        q=jsonl(folder/(arm+'.jsonl'))
        assert [r['checksum'] for r in q]==[r['checksum'] for r in logs]
    rng=np.random.default_rng([SEED,ord(c),g])
    assert len(snaps)==len(logs)==9
    roots=[(i,restore(w)) for i,w in snaps[0]['roots']]
    rowset=[]
    tree_history=set()
    for k,log in enumerate(logs):
        seed,n=rng.integers(0,2**61,2).tolist()
        assert (seed,n)==(log['seed'],log['noise_seed'])
        r,u,y=[traces[x][k] for x in ('reset','u','y')]
        assert fingerprint(r,u,y)==log['checksum']
        on=np.random.default_rng(n).normal(0,NOISE,(100,5))
        clean=np.stack([seq[k](u[:,:i]) for i in range(1,9)],axis=1)
        np.testing.assert_allclose(y,clean+on[4:].reshape(12,8,5),atol=1e-7)
        np.testing.assert_allclose(r,seq[k](np.empty((1,0,2)))+on[:4],atol=1e-7)
        ids=log["query"]
        assert len(ids)==len(set(ids))==(3 if policy=="adaptive" else 0)
        assert all(0<=i<48 for i in ids)
        design_rng=np.random.default_rng(seed)
        expected=design_rng.uniform(-1,1,(12,8,2))
        if ids:
            pool=design_rng.uniform(-1,1,(48,8,2))
            expected[6:9]=pool[ids]
        np.testing.assert_array_equal(u,expected)
        d=log['main']
        assert d['post']==digest(snaps[k]) and len(snaps[k]["factors"])==k+1
        assert d["pre"]==(logs[k-1]["main"]["post"] if k else digest(Agent().snapshot()))
        s=d['selected']
        model=restore(d['proposal'])
        assert s['keys']==model.keys()
        p=s['parents']
        a=s['action']
        tests=test_actions(seed)
        ref=[seq[k](t) for t in tests]
        row=dict(policy=policy,panel=c,stream=sid,visit=k,phase=PHASE[k],
                 action=a,family=s["family"],parents=",".join(map(str,p)),
                 sensor=s['row'],archive=d['stored'],trees=d['generated'],fresh=len(d['new_nodes']),
                 probes=100,checksum=log['checksum'])
        with np.load(folder/('forecasts%d.npz'%k)) as z:
            for h,t,true in zip(HORIZONS,tests,ref):
                np.testing.assert_allclose(z['cwm'+str(h)],model.predict(t),atol=1e-7)
                for arm in ALL:
                    forecasts=z[arm+str(h)] if arm in ARMS else neural[arm]['e%d_%d'%(k,h)]
                    assert forecasts.shape==(128,5) and np.isfinite(forecasts).all()
                    row[arm+str(h)]=loss(forecasts,true)
            row['fast8']=loss(z['fast8'],ref[0])
            old=z['menu8']
            assert len(old)==len(d["enumerated"])
            row['best_menu8']=float(abs(old-ref[0]).mean(axis=(1,2)).min())
        scale=max(.1,float(np.sqrt(((ref[0]-ref[0].mean(0))**2).mean())))
        row.update(scale=scale,located=0,strict=0,also_cold=0,base8='',qualified=0,solved=0,
            return_key=0,return_source=0,early_key=0,early_source=0,original8='',novel_success=0,
            cross_hit=0,cross_win=0,whole_win=0)
        v=row['cwm8']
        if k in (2,3,4):
            kind={2:'state',3:'sensor',4:'law'}[k]
            if k==3:
                changed=np.flatnonzero(np.abs(seq[3](u)-seq[0](u)).max(0)>1e-9)
                assert len(changed)==1
                column=int(changed[0])
            ok=a==kind and p==[0] and (kind!='sensor' or s['row']==column)
            if ok:
                m=next(w for _,w in roots if tag(w)==s['family'])
                assert [f for f in m.keys() if m.keys()[f]!=s['keys'][f]]==[kind]
                row['base8']=loss(m.predict(tests[0]),ref[0])
                row.update(located=1,strict=win(v,row['base8']))
                row['also_cold']=row['strict']*win(v,row['cold8'])
        if k==5:
            ok=(a=='combine' and p[0]==0 and d['parts']==dict(state=2,sensor=3,law=4)
                and all(ri['located'] for ri in rowset[2:5]))
            if ok:
                for name,i in d['parts'].items():
                    assert logs[i]['main']['selected']['keys'][name]==s['keys'][name]
            row.update(located=int(ok),whole_win=int(ok)*win(v,row['whole8']),
                       strict=int(ok)*win(v,min(row['whole8'],row['whole_or_cold8'])))
        if k==6:
            row['qualified']=int(row['best_menu8']>MISFIT*scale)
            row['solved']=int(v<=MISFIT*scale)
            row['novel_success']=int(bool(d['new_nodes']) and a=='invent' and row['qualified']
                                   and row['solved'] and win(v,row['best_menu8']))
        if k==7:
            original=restore(logs[g%2]['main']['proposal'])
            row.update(return_key=int(key(model)==key(original)),return_source=int(a=='keep' and p==[g%2]),
                       early_key=int(log['fast'][1]==key(original)),early_source=int(log['fast'][0]==g%2),
                       original8=loss(original.predict(tests[0]),ref[0]))
            np.testing.assert_allclose(ref[0],seq[g%2](tests[0]),atol=1e-8)
        if k==8:
            row['cross_hit']=int(a=='cross' and p==[0,1])
            if row['cross_hit']:
                assert digest(model.time.tolist())==logs[0]['main']['factors'][0]
                assert digest(model.drive.tolist())==logs[1]['main']['factors'][1]
            row['cross_win']=row['cross_hit']*win(v,min(row[f+'8'] for f in ('no_pair','whole_or_cold','cold')))
        rowset.append(row)
    return rowset

def reports(rows,out):
    write(out/'scores.csv',rows)
    details=[];means=[];comparisons=[]
    samples=np.random.default_rng(16082990).integers(0,8,(N_BOOT,4,8))
    for policy in POLICIES:
        records=[s for s in rows if s['policy']==policy]
        assert len(records)==288
        for h in (8,32):
            groups=[('all',records)]+[(str(i),[s for s in records if s['phase']==i]) for i in range(1,9)]
            groups.extend((c,[s for s in records if s['panel']==c]) for c in "abcd")
            for part,x in groups:
                means.append(dict(policy=policy,horizon=h,subset=part,n=len(x),
                         **{m:np.mean([s[m+str(h)] for s in x]) for m in ALL}))
        for m in [*PRIMARY,'sysid_cold','fixed','no_pair','no_assembly']:
            a=np.array([r['cwm8'] for r in records]).reshape(4,8,9).mean(2)
            b=np.array([r[m+'8'] for r in records]).reshape(4,8,9).mean(2)
            delta=a-b
            draws=delta[np.arange(4)[None,:,None],samples].mean((1,2))
            lo,hi=np.quantile(draws,[.025/8,1-.025/8])
            primary=policy=='adaptive' and m in PRIMARY
            comparisons.append(dict(policy=policy,arm=m,cwm=a.mean(),other=b.mean(),
                         delta=delta.mean(),lo=lo if primary else '',hi=hi if primary else '',
                         wins=int((delta<0).sum()),ties=int((delta==0).sum()),losses=int((delta>0).sum())))
        for k in range(9):
            xs=[q for q in records if q['visit']==k]
            details.append(dict(policy=policy,visit=k,n=len(xs),
               **{z:sum(row[z] for row in xs) for z in ('located','strict','also_cold','qualified','solved',
                   'return_key','return_source','early_key','early_source','novel_success','cross_hit','cross_win','whole_win')},
               called=sum(x['action']=='cross' for x in xs),combined=sum(x['action']=='combine' for x in xs),
               searched=sum(x['trees']>0 for x in xs),selected=sum(x['action']=='invent' for x in xs),
               new=sum(bool(x['fresh']) for x in xs),**{z:np.mean([float(r[z]) for r in xs if r[z]!=''])
                        if any(r[z]!='' for r in xs) else '' for z in ('fast8','cwm8','best_menu8','original8')}))
    write(out/'means.csv',means);write(out/'primary.csv',comparisons);write(out/'audit.csv',details)
    challenge=[]
    for policy in POLICIES:
        for scope in ('all','eligible'):
            xs=[r for r in rows if r['policy']==policy and r['phase']==6 and
                (scope=='all' or r['qualified'])]
            for m in ALL:
                challenge.append(dict(policy=policy,scope=scope,arm=m,n=len(xs),
                    mae=np.mean([r[m+'8'] for r in xs]) if xs else '',
                    better_than_cwm=sum(r[m+'8']<r['cwm8'] for r in xs),
                    meets_threshold=sum(r[m+'8']<=MISFIT*r['scale'] for r in xs),
                    discoveries=sum(r['novel_success'] for r in xs) if m=='cwm' else '',
                    discovery_rate=np.mean([r['novel_success'] for r in xs]) if m=='cwm' and xs else ''))
    write(out/'challenge.csv',challenge)

if __name__=='__main__':
    base=Path(sys.argv[1]).resolve()
    dest=Path(sys.argv[2]).resolve()
    digest0=ready(base)
    print("sealed",digest0,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    tasks=[(base,policy,c,g) for policy in POLICIES for c in "abcd" for g in range(8)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(chain.from_iterable(pool.map(evaluate,tasks)))
    assert ready(base)==digest0
    reports(rows,dest)
    (dest/'inputs.json').write_text(json.dumps(dict(learner=verify(True)[0],worlds=verify(True)[1],
        forecasts=digest0,scorer=sha(Path(__file__))),indent=2))
    print('PASS',len(rows),'encounters across both policies')

