"""Evaluation and identity audits. No imports by learner or runner."""
from run17 import *
from freeze import sha
from agent17 import K
from itertools import chain
import csv

ALL=ARMS+list(NEURAL)
def jlines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
def write(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
def win(a,b):return int(a<=min(.9*b,b-.05))
def mae(a,b):return float(abs(a-b).mean())
def depth(e):return 1 if e[0]=='aff' else 1+max(depth(x) for x in e[1:])
def observed_memory(raw,logs):
    """Recover the precommitted chronology without changing any predictions or bank.

    The frozen runner appends mutable lists, hence the deferred JSONL writes
    contain visits 1,2,...,8,8. Slot zero survives the second visit. Restore its
    two deterministic initialization fields and check every original digest.
    """
    assert len(raw)==len(logs)==9 and raw[-1]==raw[-2]
    first={}
    for name in MODES:
        b,=[entry for entry in raw[0][name] if entry['i']==0]
        first[name]=[dict(b,credit=0.,last=0)]
    correct=[first]+raw[:-1]
    for snap,d in zip(correct,logs):
        for name in MODES:
            assert digest(snap[name])==d['choices'][name]['after']
            assert [b['i'] for b in snap[name]]==d['choices'][name]['slots']
    return correct
def ready(base):
    verify(True)
    assert not (base/'failed').exists()
    lock={}
    for pol in POLICIES:
        for c in 'abcd':
            for g in range(8):
                f=base/pol/(c+str(g))
                assert (f/'ready').exists() and (f/'done').exists()
                for p in f.iterdir():lock[p.relative_to(base).as_posix()]=sha(p)
    p=base/'forecasts.lock'
    if not p.exists():
        with p.open('x',newline='\n') as h:h.write(json.dumps(lock,sort_keys=True,indent=1)+'\n')
    assert json.loads(p.read_text())==lock
    return sha(p)

def audit_edit(d,models):
    a=d['action'];p=d['parents'];s=d['keys']
    if not p:
        assert a in ['fresh','program']
        return
    source=models[p[0]]
    assert len(source)==5
    diff={k for k in source if s[k]!=source[k]}
    if a=='keep':assert not diff
    if a in ('sensor','state'):assert diff=={a}
    if a=='law':assert diff and diff<={'time','link'}
    if a in ('graft','patch'):assert diff=={'time'}
    if a=='cross':
        assert diff<={'drive','link'} and 'drive' in diff
        assert s['drive']==models[p[1]]['drive']
    if a=='join':
        assert 'drive' not in diff
        for k in diff:assert any(models[i][k]==s[k] for i in p[1:])

def evaluate(job):
    root,pol,c,g=job
    sid=c+str(g);f=root/pol/sid
    env=sequence(c,g)
    logs=jlines(f/'decisions.jsonl')
    mem=observed_memory(jlines(f/'snapshots.jsonl'),logs)
    neural={a:np.load(f/(a+'.npz')) for a in NEURAL}
    obs=np.load(f/'traces.npz')
    assert len(logs)==len(mem)==9
    for a in NEURAL:
        assert [r['checksum'] for r in jlines(f/(a+'.jsonl'))]==[r['checksum'] for r in logs]
    rng=np.random.default_rng([MASTER,ord(c),g])
    rows=[];seen=set()
    past={name:[] for name in MODES}
    for k,d in enumerate(logs):
        seed,n=rng.integers(0,2**61,2).tolist()
        assert (seed,n)==(d['seed'],d['noise_seed'])
        r,u,y=[obs[v][k] for v in ('reset','u','y')]
        assert fingerprint(r,u,y)==d['checksum']
        expected=acquire(env[k],mem[k-1]['value'] if k else [],seed,n,pol)
        for a,b in zip((r,u,y,d['query']),expected):np.testing.assert_array_equal(a,b)
        sensor=-1
        if k==3:
            cols=np.flatnonzero(abs(env[3](u)-env[0](u)).max(0)>1e-7)
            assert len(cols)==1
            sensor=int(cols[0])
        q=d['choices']['value']['choice']
        m=Unit.restore(d['model'])
        assert q['keys']==m.keys()
        a=q['action'];src=q['parents']
        row=dict(policy=pol,panel=c,stream=sid,visit=k,phase=max(1,k),action=a,
                 source=','.join(map(str,src)),arg=q['arg'],probe=sensor,checksum=d['checksum'],
                 nodes=len(m.ex),clipped=d['clipped']['value32'])
        for arm,count in d['clipped'].items():row['clip_'+arm]=count
        for mode in MODES:
            rec=d['choices'][mode];choice=rec['choice'];snapshot=mem[k][mode]
            assert digest(snapshot)==rec['after'] and len(snapshot)<=K
            before=mem[k-1][mode] if k else []
            assert all(i in [b['i'] for b in before] for i in choice['parents'])
            audit_edit(choice,past[mode])
            for b in snapshot:
                j=b['i']
                assert (choice['keys'] if k==j else past[mode][j])==Unit.restore(b['m']).keys()
                np.testing.assert_array_equal(b['pilot'],obs['y'][j,:3])
            past[mode].append(choice['keys'])
            row[mode+'_slots']=len(snapshot)
            row[mode+'_bytes']=rec['bytes']
            row[mode+'_evict']=int(rec['eviction']!=-1)
            row[mode+'_recall']=int(k==7 and choice['keys']==past[mode][g%2])
            row[mode+'_stored']=int(k==7 and any(b['i']==g%2 for b in before))
            row[mode+'_key_stored']=int(k==7 and any(Unit.restore(b['m']).keys()==past[mode][g%2] for b in before))
        t8,t32=test_actions(seed)
        ref=env[k](t8)
        with np.load(f/('forecasts%d.npz'%k)) as z:
            for h,t,true in [(8,t8,ref),(32,t32,env[k](t32))]:
                for arm in ALL:
                    v=z[arm+str(h)] if arm in ARMS else neural[arm]['e%d_%d'%(k,h)]
                    assert v.shape==(128,5) and np.isfinite(v).all()
                    row[arm+str(h)]=mae(v,true)
                np.testing.assert_allclose(m.rollout(t)[:,-1],z['value'+str(h)],rtol=1e-10,atol=1e-9)
            menu=abs(z['shortlist']-ref).mean((1,2))
            assert len(menu)==len(d['proposals'])
            row['old_best']=float(min(menu[:d['nprior']]))
            row['new_best']=float(min(menu[d['nprior']:]))
            assert any(p['info']['keys']==q['keys'] and abs(menu[i]-row['value8'])<1e-8
                for i,p in enumerate(d['proposals']))
        row['threshold']=.2*max(.1,float(np.sqrt(np.mean((ref-ref.mean(0))**2))))
        v=row['value8']
        novel=(a in ('program','patch') and any(depth(e)>=2 and digest(structure(e)) not in seen for e in m.ex))
        for p in d['proposals']:
            seen.update(digest(structure(e)) for e in p['program'])
        row.update(novel=int(novel),useful=int(novel)*win(v,min(row['plain8'],row['no_new8'])),
               drop_gain=int(bool(m.ex))*win(v,row['drop8']),erase_gain=int(bool(m.ex))*win(v,row['ablate8']),
               located=0,strict=0,cold_win=0,eligible=0,discovery=0,solved=0,early=0,base='',original='',
               cross=0,available=0,reverse='',correct='',cross_win=0,assembled=0,node_gain=0)
        if a in ('patch','graft'):
            original=Unit.restore(logs[src[0]]['model'])
            if a=='patch':
                assert len(m.ex)==len(original.ex)
                assert any(original.ex[:j]+original.ex[j+1:]==m.ex[:-1] and
                    np.array_equal(np.delete(original.E,j,axis=0),m.E[:-1]) for j in range(len(original.ex)))
            else:assert m.ex==logs[src[1]]['model']['ex'] and not original.ex
            for field in ['w','b','state','sensor','drive','link']:
                np.testing.assert_array_equal(getattr(original,field),getattr(m,field))
            row['node_gain']=win(v,min(row['no_'+a+'8'],row['cold8']))
        if k in (2,3,4):
            orig=Unit.restore(logs[0]['model'])
            row['base']=mae(orig.rollout(t8)[:,-1],ref)
            kind={2:'state',3:'sensor',4:'law'}[k]
            match=(a==kind and src==[0])
            if match and k==3:
                changed=np.flatnonzero(np.any(orig.sensor!=m.sensor,axis=0))
                match=(changed.tolist()==[sensor])
            row['located']=int(match)
            row['strict']=int(match)*win(v,row['base'])
            row['cold_win']=row['strict']*win(v,row['cold8'])
        if k==5:
            ok=a=='join' and src==[0,2,3,4] and all(z['located'] for z in rows[2:5])
            if ok:
                for part,j in [('state',2),('sensor',3),('time',4),('link',4),('drive',0)]:
                    assert q['keys'][part]==past['value'][j][part]
            row['assembled']=int(ok)
            row['strict']=int(ok)*win(v,min(row['whole8'],row['either8']))
        if k==6:
            row['eligible']=int(row['old_best']>row['threshold'])
            row['solved']=int(v<=row['threshold'])
            row['discovery']=int(novel)*row['eligible']*row['solved']*win(v,row['old_best'])
        if k==7:
            orig=Unit.restore(logs[g%2]['model'])
            np.testing.assert_allclose(env[g%2](t8),ref,atol=1e-9)
            row['early']=int(d['alternatives']['fast']['keys']==orig.keys())
            row['original']=mae(orig.rollout(t8)[:,-1],ref)
        if k==8:
            row['cross']=int(a=='cross' and src==[0,1])
            for i,p in enumerate(d['proposals']):
                f0=p['info']
                if f0['action']!='cross':continue
                if f0['parents']==[0,1]:row.update(available=1,correct=float(menu[i]))
                if f0['parents']==[1,0]:row.update(reverse=float(menu[i]))
            if row['cross']:assert abs(row['correct']-v)<1e-8
            row['cross_win']=row['cross']*win(v,min(row['no_cross8'],row['either8'],row['cold8']))
        rows.append(row)
    return rows

def tables(rows,out):
    comps=[];means=[];counts=[];tails=[];analysis=[];memory=[]
    draws=np.random.default_rng(1708711).integers(0,8,(20000,4,8))
    for pol in POLICIES:
        r=[s for s in rows if s['policy']==pol]
        assert len(r)==288
        for arm in MODES:
            for label in ['all','A','B']:
                subset=[z for z in r if label=='all' or 'AB'[int(z['stream'][1])%2]==label]
                recalled=[z for z in subset if z['visit']==7]
                memory.append(dict(policy=pol,arm=arm,returning=label,n=len(recalled),
                        stored_visit=sum(s[arm+'_stored'] for s in recalled),
                        stored_key=sum(s[arm+'_key_stored'] for s in recalled),
                        restored=sum(s[arm+'_recall'] for s in recalled),early=sum(s['early'] for s in recalled) if arm=='value' else '',
                        error=np.mean([s[arm+'8'] for s in recalled]),peak_bytes=max(s[arm+'_bytes'] for s in subset),
                        evictions=sum(s[arm+'_evict'] for s in subset)))
        for h in (8,32):
            for part in ['all',*'abcd',*range(1,9),'late']:
                a=[x for x in r if part=='all' or x['panel']==part or x['phase']==part or
                      (part=='late' and x['visit']>=6)]
                means.append(dict(policy=pol,h=h,part=part,n=len(a),
                    **{m:np.mean([x[m+str(h)] for x in a]) for m in ALL}))
            for m in ALL:
                late=m in ('fifo','lru','diverse')
                primary=pol=='adaptive' and (m in ('legacy','sysid','sysid_cold','off','plain') or (h==8 and late))
                z=np.array([[s[k+str(h)] for s in r] for k in ('value',m)]).reshape(2,4,8,9)
                per=z[:,:,:,(6 if late else 0):].mean(-1)
                diff=per[0]-per[1]
                if primary:
                    sim=diff[np.arange(4)[None,:,None],draws].mean((1,2))
                    lo,hi=np.quantile(sim,[.025/13,1-.025/13])
                else:lo=hi=''
                comps.append(dict(policy=pol,h=h,scope='late' if late else 'all',arm=m,
                        new=per[0].mean(),base=per[1].mean(),delta=diff.mean(),lo=lo,hi=hi,
                        wins=int((diff<0).sum()),ties=int((diff==0).sum()),loss=int((diff>0).sum())))
                tails.append(dict(policy=pol,h=h,arm=m,p95_visit=np.quantile(z[1],.95),
                            max_visit=z[1].max(),worst_stream=z[1].mean(2).max(),
                            clip_fraction=sum(x['clip_'+m+str(h)] for x in r)/(len(r)*128*h*5)
                            if 'clip_'+m+str(h) in r[0] else ''))
        for k in [*range(9),'all']:
            a=[s for s in r if s['visit']==k or k=='all']
            indicators='located strict cold_win assembled eligible solved discovery early available cross cross_win novel useful drop_gain erase_gain node_gain'.split()
            indicators.extend(m+suffix for m in MODES for suffix in ['_recall','_stored','_evict'])
            counts.append(dict(policy=pol,visit=k,n=len(a),program_used=sum(s['nodes']>0 for s in a),
                     **{x:sum(s[x] for s in a) for x in indicators},
                     **{'selected_'+t:sum(s['action']==t for s in a)
                         for t in ('fresh','program','keep','state','sensor','law','cross','patch','graft','join')}))
        for m in ALL:
            for scope in ['all','qualified']:
                x=[s for s in r if s['visit']==6 and (s['eligible'] or scope=='all')]
                analysis.append(dict(policy=pol,group=scope,n=len(x),arm=m,
                      average=np.mean([s[m+'8'] for s in x]) if x else '',
                      meets=sum(s[m+'8']<=s['threshold'] for s in x),
                      lower=sum(s[m+'8']<s['value8'] for s in x),
                      discovery_rate=np.mean([s['discovery'] for s in x]) if m=='value' and x else ''))
    assert sum(c['lo']!='' for c in comps)==13
    write(out/'memory.csv',memory)
    for name,records in [('primary',comps),('means',means),('counts',counts),('tail',tails),('challenge',analysis)]:
        write(out/(name+'.csv'),records)

if __name__=='__main__':
    base=Path(sys.argv[1]).resolve(); dest=Path(sys.argv[2]).resolve()
    d0=ready(base)
    print('Sealed',d0,flush=True)
    tasks=[(base,pol,c,g) for pol in POLICIES for c in 'abcd' for g in range(8)]
    with ProcessPoolExecutor(max_workers=7) as pool:
        rows=list(chain.from_iterable(pool.map(evaluate,tasks)))
    assert ready(base)==d0 and len(rows)==576
    dest.mkdir(exist_ok=False)
    write(dest/'scores.csv',rows)
    tables(rows,dest)
    h,w=verify(True)
    (dest/'inputs.json').write_text(json.dumps(dict(learner=h,worlds=w,forecasts=d0,scorer=sha(Path(__file__))),indent=1))
    print('PASS',len(rows))

