"""Fresh low-budget replication on all m/n devices. Same prior and margins.
Prospectively identified targets m2/m3. Validate before inspecting clean test losses."""
from second import *
from short import group
def lock(seal=False):
    check()
    files=['final.lock','short.py','replication.py','REPLICATION.md']
    dig={k:sha(P/k) for k in files}
    p=P/'replication.lock'
    if seal:
        with p.open('x',encoding='utf8') as f:f.write(dump(dig))
    assert json.loads(p.read_text('utf8'))==dig
def probes3(c,g,s,k):
    return np.random.default_rng([211702,ord(c),g,s,k,8]).uniform(-1,1,(512,8,2))
def capture(job):
    root,c,g,s=job;d=root/(c+str(g)+'_'+str(s));d.mkdir()
    a=Refit();logs=[];paid={};pred={}
    for k,(_,dev) in enumerate(systems(c,g)):
        tag=str(k)+'_'
        rng=np.random.default_rng([211701,ord(c),g,s,k])
        u=rng.uniform(-1,1,(12 if k<3 else 3,8,2))
        r=dev(np.empty((4,0,2)))+rng.normal(0,.06,(4,5))
        y=np.stack([dev(u[:,:t]) for t in range(1,9)],axis=1)+rng.normal(0,.06,(len(u),8,5))
        paid.update({tag+'r':r,tag+'u':u,tag+'y':y})
        controls,z,prior,fresh,fixed=a.train(r,u,y)
        z['fit']=key([r,u,y]);logs.append(z)
        if k in (0,2):continue
        t=probes3(c,g,s,k)
        for name,m in controls.items():pred[tag+name]=m.rollout(t)[:,-1]
        pred[tag+'fixed_set']=np.stack([m.rollout(t)[:,-1] for m in fixed])
        if k==1:
            prior.append(identify(u,y,r))
            pred[tag+'prior']=np.stack([m.rollout(t)[:,-1] for m in prior])
            pred[tag+'fresh']=np.stack([m.rollout(t)[:,-1] for m in fresh])
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez(d/'paid.npz',**paid);np.savez(d/'pred.npz',**pred)
    (d/'log.jsonl').write_text(''.join(dump(z)+'\n' for z in logs),encoding='utf8',newline='\n')
def record(root):
    return {p.relative_to(root).as_posix():sha(p) for _,c,g,s in group(root)
            for p in [root/(c+str(g)+'_'+str(s))/name for name in ['paid.npz','pred.npz','log.jsonl']]}
def measure(job):
    root,c,g,s=job;sid=c+str(g);d=root/(sid+'_'+str(s))
    logs=[json.loads(z) for z in (d/'log.jsonl').read_text('utf8').splitlines()]
    seen=set();memory=[];rows=[]
    with np.load(d/'paid.npz') as obs,np.load(d/'pred.npz') as pred:
        for k,(role,dev) in enumerate(systems(c,g)):
            tag=str(k)+'_';z=logs[k]
            r,u,y=[obs[tag+name] for name in 'ruy']
            assert z['fit']==key([r,u,y]) and len(y)==(12 if k<3 else 3)
            assert min(z['order'],key=z['scores'].get)==z['winner']
            assert z['created']==(z['winner'] in z['proposed'])
            assert z['novel']==(z['created'] and shape(z['op']) not in seen)
            assert z['shapes']=={n:shape(q) for n,q in z['proposed'].items()}
            seen.update(z['shapes'].values())
            if z['created']:
                assert z['op']==z['proposed'][z['winner']]
                memory=(memory+[[k,key(z['op'])]])[-4:]
            if z['src']>=0:
                assert z['src']<k and [z['src'],key(z['op'])] in memory
                assert logs[z['src']]['op']==z['op']
            assert z['memory']==memory
            if k in (0,2):continue
            x=probes3(c,g,s,k);truth=dev(x)
            if z['op']:np.testing.assert_allclose(Model(z['op'],r,u,y).rollout(x)[:,-1],pred[tag+'main'],atol=1.e-9)
            row=dict(stream=sid,rep=s,role=role,winner=z['winner'],source=z['src'],from_c=int(z['src']==1),
                       reuse=int(z['src']>=0),novel=int(z['novel']),shape=shape(z['op']) if z['op'] else '',threshold=line(truth))
            for name in ['main','noreuse','stage21','cold','clear','instant','nopair']:
                row[name]=mae(pred[tag+name],truth)
            best=lambda name:float(abs(pred[tag+name]-truth).mean((1,2)).min())
            row['fixed_best']=best('fixed_set')
            e=row['main']
            if role=='C':
                a=best('prior');b=best('fresh')
                assert a<=min(row['stage21'],row['fixed_best'])+1e-10
                row.update(prior=a,possible=int(b<=row['threshold']<a and win(b,a)),
                    confirmed=int(z['novel'] and e<=row['threshold']<a and win(e,a,row['clear'],row['instant'])))
            if role=='R':
                row['strict']=int(row['from_c'] and win(e,*[row[k] for k in ['noreuse','stage21','cold','clear','instant','fixed_best']]))
            rows.append(row)
    for q in rows:
        if q['role']=='R':q['joint']=rows[0]['confirmed']*q['strict']
    return rows
def rerun(root,n):
    lock()
    root.mkdir(exist_ok=False)
    with ProcessPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(capture,group(root)),1):
            if i%12==0:print('replicated',i,flush=True)
        before=record(root)
        (root/'forecasts.lock').write_text(dump(before),encoding='utf8')
        rows=[v for a in pool.map(measure,group(root)) for v in a]
    assert len(rows)==144 and before==record(root)
    lock()
    save(P/'results/replication.csv',rows)
    for c in ['mn','m','n']:
        for role in 'CRN':
            a=[r for r in rows if r['stream'][0] in c and r['role']==role]
            print(c,role,'main/noreuse/21',*[round(mean(r[k] for r in a),6) for k in ['main','noreuse','stage21']])
            for k in ({'R':['from_c','strict','joint'],'C':['confirmed'],'N':['reuse']}[role]):
                print(k,*[sorted(r['stream'] for r in a if r[k] and r['rep']==i) for i in range(3)])
if __name__=='__main__':
    if sys.argv[1]=='seal':lock(True)
    else:rerun(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
