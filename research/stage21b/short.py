"""Exploratory budget test, only m and n. Original coefficient/ranking logic.
Reuse the first 3 iid measurements from R and N. Replay state through both visits.
No claim about active probes can follow from this no-extra-probe variant."""
from second import *
def group(root):
    return [(root,c,g,s) for g in range(8) for c in 'mn' for s in range(3)]
def run_short(job):
    root,c,g,s=job
    sid=c+str(g)
    q=P/'fullruns'/(sid+'_'+str(s))
    dest=root/q.name;dest.mkdir()
    orig=[json.loads(z) for z in (q/'log.jsonl').read_text('utf8').splitlines()]
    agent=Refit()
    records=[];arrays={}
    with np.load(q/'paid.npz') as db:
        for k in range(5):
            tag=str(k)+'_'
            r,u,y=[db[tag+a] for a in ('r','u','y')]
            assert len(y)==(12 if k<3 else 3)
            m,log,_,_,fix=agent.train(r,u,y)
            if k<3:
                assert log['winner']==orig[k]['winner'] and log['op']==orig[k]['op']
                assert key(log['scores'])==key(orig[k]['scores'])
            log['fit']=key([r,u,y]);records.append(log)
            if k<3:continue
            for n in (512,4096):
                x=tests(c,g,s,k,8) if n==512 else np.random.default_rng([211630,ord(c),g,s,k]).uniform(-1,1,(4096,8,2))
                for arm in ['main','noreuse','cold','clear','instant','stage21']:
                    arrays[tag+arm+str(n)]=m[arm].rollout(x)[:,-1]
                arrays[tag+'fixed'+str(n)]=np.stack([t.rollout(x)[:,-1] for t in fix])
    (dest/'log.jsonl').write_text(''.join(dump(z)+'\n' for z in records),encoding='utf8',newline='\n')
    np.savez(dest/'pred.npz',**arrays)
    return sid
def short_manifest(root):
    return {p.relative_to(root).as_posix():sha(p) for _,c,g,s in group(root)
        for p in [root/(c+str(g)+'_'+str(s))/name for name in ['log.jsonl','pred.npz']]}
def evaluate_short(job):
    root,c,g,s=job;sid=c+str(g);path=root/(sid+'_'+str(s))
    logs=[json.loads(z) for z in (path/'log.jsonl').read_text('utf8').splitlines()]
    rows=[]
    with np.load(path/'pred.npz') as db:
        for k,(role,device) in enumerate(systems(c,g)):
            if k<3:continue
            z=logs[k]
            assert min(z['order'],key=z['scores'].get)==z['winner']
            if z['src']>=0:assert z['op']==logs[z['src']]['op'] and logs[z['src']]['created']
            for n in (512,4096):
                x=tests(c,g,s,k,8) if n==512 else np.random.default_rng([211630,ord(c),g,s,k]).uniform(-1,1,(4096,8,2))
                truth=device(x)
                grab=lambda name:db[str(k)+'_'+name+str(n)]
                row=dict(stream=sid,rep=s,role=role,probes=n,winner=z['winner'],source=z['src'],reuse=int(z['src']>=0),
                         from_c=int(z['src']==1))
                for arm in ['main','noreuse','cold','clear','instant','stage21']:row[arm]=mae(grab(arm),truth)
                row['fixed_best']=float(abs(grab('fixed')-truth).mean((1,2)).min())
                row['strict']=int(role=='R' and z['src']==1 and win(row['main'],*[row[k] for k in ['noreuse','cold','clear','instant','stage21','fixed_best']]))
                rows.append(row)
    return rows
def short(root,n):
    check();ensure(P/'fullruns')
    root.mkdir(exist_ok=False)
    with ProcessPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(run_short,group(root)),1):
            if i%12==0:print('short',i,flush=True)
        before=short_manifest(root)
        (root/'forecasts.lock').write_text(dump(before),encoding='utf8')
        rows=[v for z in pool.map(evaluate_short,group(root)) for v in z]
    assert len(rows)==192 and short_manifest(root)==before
    prev0={(r['stream'],int(r['rep'])):r for r in read(P/'results/full/scores.csv') if r['role']=='C'}
    for r in rows:r['joint']=int(prev0[r['stream'],r['rep']]['confirmed'])*r['strict']
    save(P/'results/short.csv',rows)
    for c in ['mn','m','n']:
        for role in 'RN':
            for n0 in [512,4096]:
                d=[r for r in rows if r['role']==role and r['stream'][0] in c and r['probes']==n0]
                print(c,role,n0,*(round(mean(r[k] for r in d),6) for k in ['main','noreuse','stage21']),
                    *(sum(r[k] for r in d) for k in ['reuse','from_c','strict','joint']))
                if c=='mn' and role=='R':
                    for k in ['strict','joint']:
                        print(k,[sorted(r['stream'] for r in d if r['rep']==s and r[k]) for s in range(3)])
if __name__=='__main__':short(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
